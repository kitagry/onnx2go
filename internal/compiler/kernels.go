package compiler

import (
	"fmt"
	"strings"
)

type emitter struct {
	strings.Builder
	partialSums bool
}

func (e *emitter) line(format string, args ...any) { fmt.Fprintf(e, format+"\n", args...) }
func kernels(width, head, lanes int, search, partialSums bool) []byte {
	target, round := "amd64.v4", "RoundScaled(0)"
	bits := fmt.Sprintf("AsFloat32x%d()", lanes)
	switch lanes {
	case 4:
		target, round = "arm64", "Round()"
		bits = "ToBits().BitsToFloat32()"
	case 8:
		target, round = "amd64.v3 && !amd64.v4", "Round()"
	}
	e := emitter{partialSums: partialSums}
	e.line(`//go:build goexperiment.simd && %s

package main
import "simd/archsimd"
const lanes=%d
type vector=archsimd.Float32x%d
func loadVec(x []float32) vector{return archsimd.LoadFloat32x%d(x)}
func splat(x float32)vector{return archsimd.BroadcastFloat32x%d(x)}
func nearest(x vector)vector{return x.%s}
func pow2(n vector)vector{return n.Add(splat(127)).ConvertToInt32().ShiftAllLeft(23).%s}
func vectorAV(values [][headWidth]float32,scores,dst []float32){`, target, lanes, lanes, lanes, lanes, round, bits)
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
	exactRows := search && width == 384 && lanes == 8 && !partialSums
	if search {
		if exactRows {
			e.line(`func exactRows() bool { return archsimd.X86.AVX512() }
func tripleRows(rows int) int {
 bulk:=rows/3*3
 if rows>=4 && rows-bulk==1 {return rows-4}
 return bulk
}`)
		} else {
			e.line("func exactRows() bool { return false }")
		}
	}
	projection := func(name string, k, n int, residual bool) {
		if lanes == 8 && !search || exactRows {
			e.line(`func %[1]s(x,w,r,y []float32) {
 if archsimd.X86.AVX512() {
  %[1]sAVX512(x,w,r,y)
 } else {
  %[1]sAVX2(x,w,r,y)
 }
 }`, name)
			e.tiled(name+"AVX2", k, n, 8, residual, 1)
			if search {
				e.searchPanels(name+"AVX512", k, n)
			} else if name == "wi" || name == "wo" {
				e.pairedPanels(name+"AVX512", k, n, residual)
			} else {
				e.tiled(name+"AVX512", k, n, 16, residual, 1)
			}
			return
		}
		e.tiled(name, k, n, lanes, residual, max(1, lanes/8))
	}
	projection("qkv", width, 3*width, false)
	projection("proj", width, width, !search)
	intermediate := 4 * width
	if width == 768 {
		intermediate = 1152
		projection("decoder", width, 50368, false)
	}
	input := intermediate
	if !search {
		input *= 2
	}
	projection("wi", width, input, false)
	projection("wo", intermediate, width, !search)
	if !search {
		e.tiled("dense", width, width, lanes, false, max(1, lanes/8))
	}
	return []byte(e.String())
}

func (e *emitter) tiled(name string, k, n, lanes int, residual bool, unroll int) {
	e.line(`func %s(x,w,r,y []float32){
 for j:=0;j<%d;j+=16{
 panel:=(*[%d]float32)(w[j*%d:])
 for i:=0;i<len(x)/%d;i+=4{`, name, n, k*16, k, k)
	e.tileRows(k, n, lanes, residual, unroll, 4, 16/lanes)
	e.line("}}}")
}

func (e *emitter) pairedPanels(name string, k, n int, residual bool) {
	e.line(`func %s(x,w,r,y []float32){
 for j:=0;j<%d;j+=32{
 panel:=(*[%d]float32)(w[j*%d:])
 bulk:=len(x)/%d*6
 for i:=0;i<bulk;i+=3{`, name, n, k*32, k, k*6)
	e.tileRows(k, n, 16, residual, 1, 3, 2)
	e.line("};for i:=bulk;i<len(x)/%d;i+=2{", k)
	e.tileRows(k, n, 16, residual, 1, 2, 2)
	e.line("}}}")
}

func (e *emitter) tileRows(k, n, lanes int, residual bool, unroll, rows, blocks int) {
	for a := range rows {
		e.line("row%d:=(*[%d]float32)(x[(i+%d)*%d:])", a, k, a, k)
	}
	for a := range rows {
		for b := range blocks {
			e.line("var c%d_%d archsimd.Float32x%d", a, b, lanes)
		}
	}
	if e.partialSums {
		e.line("for start:=0;start<%d;start+=256{", k)
		for a := range rows {
			for b := range blocks {
				e.line("prev%d_%d:=c%d_%d;c%d_%d=archsimd.Float32x%d{}", a, b, a, b, a, b, lanes)
			}
		}
		e.line("for p:=start;p<min(start+256,%d);p+=%d{", k, unroll)
	} else {
		e.line("for p:=0;p<%d;p+=%d{", k, unroll)
	}
	for u := range unroll {
		e.line("{")
		for b := range blocks {
			col := b * lanes
			offset := (col/16*k+u)*16 + col%16
			e.line("w%d:=archsimd.LoadFloat32x%dArray((*[%d]float32)(panel[p*16+%d:]))", b, lanes, lanes, offset)
		}
		for a := range rows {
			e.line("x%d:=archsimd.BroadcastFloat32x%d(row%d[p+%d])", a, lanes, a, u)
			for b := range blocks {
				e.line("c%d_%d=x%d.MulAdd(w%d,c%d_%d)", a, b, a, b, a, b)
			}
		}
		e.line("}")
	}
	e.line("}")
	if e.partialSums {
		for a := range rows {
			for b := range blocks {
				e.line("c%d_%d=prev%d_%d.Add(c%d_%d)", a, b, a, b, a, b)
			}
		}
		e.line("}")
	}
	for a := range rows {
		for b := range blocks {
			index := fmt.Sprintf("(i+%d)*%d+j+%d", a, n, b*lanes)
			add := ""
			if residual {
				add = fmt.Sprintf(".Add(archsimd.LoadFloat32x%d(r[%s:]))", lanes, index)
			}
			e.line("c%d_%d%s.Store(y[%s:])", a, b, add, index)
		}
	}
}
