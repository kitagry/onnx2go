package compiler

func (e *emitter) searchPanels(name string, k, n int) {
	e.line(`func %s(x,w,r,y []float32){
 rows:=len(x)/%d
 for j:=0;j<%d;j+=32{
 panel:=(*[%d]float32)(w[j*%d:])
 i:=0
 for ;i+3<=rows;i+=3{`, name, k, n, k*32, k)
	e.tileRows(k, n, 16, false, 1, 3, 2)
	e.line("};if rows-i==2{")
	e.tileRows(k, n, 16, false, 1, 2, 2)
	e.line("}else if rows-i==1{")
	e.tileRows(k, n, 16, false, 1, 1, 2)
	e.line("}}}")
}
