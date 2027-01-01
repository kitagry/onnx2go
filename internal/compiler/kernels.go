package compiler

import (
	"fmt"
	"strings"
)

type emitter struct{ strings.Builder }

func (e *emitter) line(format string, args ...any) { fmt.Fprintf(e, format+"\n", args...) }
func kernels(width, head, lanes int, search bool) []byte {
	target, round := "amd64.v4", "RoundScaled(0)"
	bits := fmt.Sprintf("AsFloat32x%d()", lanes)
	finite := "x.Abs().LessEqual(splat(math.MaxFloat32)).ToBits() == (1<<lanes)-1"
	switch lanes {
	case 4:
		target, round = "arm64", "Round()"
		bits = "ToBits().BitsToFloat32()"
		finite = "x.Abs().ToBits().ReduceMax() <= math.Float32bits(math.MaxFloat32)"
	case 8:
		target, round = "amd64.v3 && !amd64.v4", "Round()"
	}
	imports := ""
	if !search {
		imports = `import "math"`
	}
	var e emitter
	e.line(`//go:build goexperiment.simd && %s

package main
import "simd/archsimd"
%s
const lanes=%d
type vector=archsimd.Float32x%d
func loadVec(x []float32) vector{return archsimd.LoadFloat32x%d(x)}
func splat(x float32)vector{return archsimd.BroadcastFloat32x%d(x)}
func nearest(x vector)vector{return x.%s}
func pow2(n vector)vector{return n.Add(splat(127)).ConvertToInt32().ShiftAllLeft(23).%s}
`, target, imports, lanes, lanes, lanes, lanes, round, bits)
	if !search {
		e.line("func allFinite(x vector)bool{return %s}", finite)
	}
	e.line(`
func vectorAV(values [][headWidth]float32,scores,dst []float32){`)
	for j := 0; j < head; j += lanes {
		e.line("var v%d vector", j)
	}
	e.line("for i,a:=range scores{row:=&values[i];x:=splat(a)")
	for j := 0; j < head; j += lanes {
		e.line("v%d=x.MulAdd(loadVec(row[%d:]),v%d)", j, j, j)
	}
	e.line("}")
	for j := 0; j < head; j += lanes {
		e.line("v%d.Store(dst[%d:])", j, j)
	}
	e.line("}")
	e.tiled("qkv", width, 3*width, lanes, false)
	e.tiled("proj", width, width, lanes, !search)
	expansion := 4
	if !search {
		expansion = 8
	}
	e.tiled("wi", width, expansion*width, lanes, false)
	e.tiled("wo", 4*width, width, lanes, !search)
	if !search {
		e.tiled("dense", width, width, lanes, false)
	}
	return []byte(e.String())
}
func (e *emitter) tiled(name string, k, n, lanes int, residual bool) {
	blocks, unroll := 16/lanes, max(1, lanes/8)
	e.line(`func %s(x,w,r,y []float32){
 for j:=0;j<%d;j+=16{
 panel:=(*[%d]float32)(w[j*%d:])
 for i:=0;i<len(x)/%d;i+=4{`, name, n, k*16, k, k)
	for a := range 4 {
		e.line("row%d:=(*[%d]float32)(x[(i+%d)*%d:])", a, k, a, k)
	}
	for a := range 4 {
		for b := range blocks {
			e.line("var c%d_%d vector", a, b)
		}
	}
	e.line("for p:=0;p<%d;p+=%d{", k, unroll)
	for u := range unroll {
		e.line("{")
		for b := range blocks {
			e.line("w%d:=archsimd.LoadFloat32x%dArray((*[%d]float32)(panel[p*16+%d:]))", b, lanes, lanes, u*16+b*lanes)
		}
		for a := range 4 {
			e.line("x%d:=archsimd.BroadcastFloat32x%d(row%d[p+%d])", a, lanes, a, u)
			for b := range blocks {
				e.line("c%d_%d=x%d.MulAdd(w%d,c%d_%d)", a, b, a, b, a, b)
			}
		}
		e.line("}")
	}
	e.line("}")
	for a := range 4 {
		for b := range blocks {
			index := fmt.Sprintf("(i+%d)*%d+j+%d", a, n, b*lanes)
			add := ""
			if residual {
				add = fmt.Sprintf(".Add(archsimd.LoadFloat32x%d(r[%s:]))", lanes, index)
			}
			e.line("c%d_%d%s.Store(y[%s:])", a, b, add, index)
		}
	}
	e.line("}}}")
}
