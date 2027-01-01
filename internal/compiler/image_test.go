package compiler

import "testing"

func imageModel() *Model {
	m := denseModel()
	g := m.Graph
	d := g.Inputs[0].Type.Tensor.Shape
	d.Dims = append(d.Dims, &Dim{Size: new(int64(1))}, &Dim{Size: new(int64(1))})
	n := node("BatchNormalization", "y", "flat", "scale", "bias", "mean", "variance")
	n.Attr = []*Attribute{{Name: "epsilon", Kind: 1, F: 1}, {Name: "training_mode", Kind: 2}}
	g.Nodes = []*Node{node("Flatten", "flat", "x"), n}
	g.Outputs[0].Type.Tensor.Shape.Dims = d.Dims[:2]
	g.Weights = nil
	for i, k := range n.In[1:] {
		g.Weights = append(g.Weights, &Tensor{Name: k, Kind: 1, Dims: []int64{2}, Floats: [][]float32{{2, -1}, {1, 2}, {3, 4}, {3, 0}}[i]})
	}
	return m
}

func TestImage(t *testing.T) {
	runGenerated(t, imageModel(), `package model
import("testing";"slices")
func TestRun(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 in:=Input{X:Image{Shape:[]int{2,2,1,1},Data:[]float32{4,5,6,7}}}
 out,e:=m.Run(t.Context(),in)
 if e!=nil||!slices.Equal(out.Y.Data,[]float32{2,1,4,-1}){t.Fatal(out,e)}
 for _,shape:=range [][]int{{2,1,1,2},{2,2},{1,2,1,1}}{
 in.X.Shape=shape
 if _,e=m.Run(t.Context(),in);e==nil{t.Fatal(shape)}
 }
}`)
}

func TestImageView(t *testing.T) {
	m := imageModel()
	g := m.Graph
	g.Nodes = g.Nodes[:1]
	g.Weights = nil
	g.Outputs[0].Name = "flat"
	runGenerated(t, m, `package model
import "testing"
func TestView(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 data:=[]float32{4,5,6,7}
 out,e:=m.Run(t.Context(),Input{X:Image{Shape:[]int{2,2,1,1},Data:data}})
 if e!=nil||out.Flat.Rows!=2||out.Flat.Cols!=2||&out.Flat.Data[0]!=&data[0]{t.Fatal(out,e)}
}`)
}

func TestInvalidImage(t *testing.T) {
	for name, change := range map[string]func(*Graph){
		"axis":      func(g *Graph) { g.Nodes[0].Attr = []*Attribute{{Name: "axis", Kind: 2, I: 2}} },
		"training":  func(g *Graph) { g.Nodes[1].Attr[1].I = 1 },
		"variance":  func(g *Graph) { g.Weights[3].Floats[0] = -1 },
		"channels":  func(g *Graph) { g.Weights[0].Dims = []int64{1, 2} },
		"dynamic":   func(g *Graph) { g.Inputs[0].Type.Tensor.Shape.Dims[3] = &Dim{Symbol: "width"} },
		"overflow":  func(g *Graph) { g.Inputs[0].Type.Tensor.Shape.Dims[3] = &Dim{Size: new(int64(1 << 62))} },
		"epsilon":   func(g *Graph) { g.Nodes[1].Attr[0].F = -1 },
		"duplicate": func(g *Graph) { g.Nodes[1].Attr[1] = g.Nodes[1].Attr[0] },
		"branch": func(g *Graph) {
			g.Nodes[1].In[0] = "x"
			g.Outputs = append(g.Outputs, &Value{Name: "flat", Type: g.Outputs[0].Type})
		},
	} {
		m := imageModel()
		change(m.Graph)
		if _, err := Analyze(m); err == nil {
			t.Error(name)
		}
	}
}

func TestImageTraversal(t *testing.T) {
	m := imageModel()
	g := m.Graph
	g.Nodes = []*Node{node("Add", "const", "bias", "mean"), g.Nodes[0], node("Add", "y", "const", "flat")}
	if _, err := Analyze(m); err != nil {
		t.Fatal(err)
	}
}

func TestImageSmallBias(t *testing.T) {
	m := imageModel()
	for i, v := range []float32{1, 0.001, 100000, 0} {
		m.Graph.Weights[i].Floats[0] = v
	}
	runGenerated(t, m, `package model
import "testing"
func TestBias(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 out,e:=m.Run(t.Context(),Input{X:Image{Shape:[]int{1,2,1,1},Data:[]float32{100000,0}}})
 if e!=nil||out.Y.Data[0]!=0.001{t.Fatal(out,e)}
}`)
}
