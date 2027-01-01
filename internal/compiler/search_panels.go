package compiler

func (e *emitter) searchPanels(name string, k, n int) {
	e.line(`func %s(x,w,r,y []float32){
 rows:=len(x)/%d
 bulk:=rows/4*4
 for j:=0;j<%d;j+=48{
 panel:=(*[%d]float32)(w[j*%d:])
 i:=0
 for ;i<bulk;i+=4{`, name, k, n, k*48, k)
	e.permuteRows(k, n, 4)
	e.line("};switch rows-i{")
	for rows := 3; rows >= 1; rows-- {
		e.line("case %d:", rows)
		e.permuteRows(k, n, rows)
	}
	e.line("}}}")
}

func (e *emitter) permuteRows(k, n, rows int) {
	for a := range rows {
		e.line("row%d:=(*[%d]float32)(x[(i+%d)*%d:])", a, k, a, k)
		for b := range 3 {
			e.line("var c%d_%d archsimd.Float32x16", a, b)
		}
	}
	e.line("for start:=0;start<%d;start+=16{", k)
	for a := range rows {
		e.line("src%d:=archsimd.LoadFloat32x16(row%d[start:])", a, a)
	}
	e.line("for q:=0;q<16;q++{p:=start+q;index:=archsimd.BroadcastUint32x16(uint32(q))")
	for b := range 3 {
		e.line("w%d:=archsimd.LoadFloat32x16Array((*[16]float32)(panel[p*16+%d:]))", b, b*k*16)
	}
	for a := range rows {
		e.line("x%d:=src%d.Permute(index)", a, a)
		for b := range 3 {
			e.line("c%d_%d=x%d.MulAdd(w%d,c%d_%d)", a, b, a, b, a, b)
		}
	}
	e.line("}}")
	for a := range rows {
		for b := range 3 {
			e.line("c%d_%d.Store(y[(i+%d)*%d+j+%d:])", a, b, a, n, b*16)
		}
	}
}
