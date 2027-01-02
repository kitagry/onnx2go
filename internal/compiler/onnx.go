package compiler

import "github.com/gogo/protobuf/proto"

func (m *Model) Reset()                  { *m = Model{} }
func (m *Model) String() string          { return "ONNX" }
func (m *Model) ProtoMessage()           {}
func Decode(data []byte) (*Model, error) { m := new(Model); return m, proto.Unmarshal(data, m) }

type Model struct {
	Graph     *Graph   `protobuf:"bytes,7,opt,name=Graph"`
	Sets      []*Set   `protobuf:"bytes,8,rep,name=Sets"`
	Functions [][]byte `protobuf:"bytes,25,rep,name=Functions"`
}
type Set struct {
	Domain  string `protobuf:"bytes,1,opt,name=Domain"`
	Version int64  `protobuf:"varint,2,opt,name=Version"`
}
type Graph struct {
	Nodes   []*Node   `protobuf:"bytes,1,rep,name=Nodes"`
	Weights []*Tensor `protobuf:"bytes,5,rep,name=Weights"`
	Inputs  []*Value  `protobuf:"bytes,11,rep,name=Inputs"`
	Outputs []*Value  `protobuf:"bytes,12,rep,name=Outputs"`
	Sparse  [][]byte  `protobuf:"bytes,15,rep,name=Sparse"`
}
type Value struct {
	Name string `protobuf:"bytes,1,opt,name=Name"`
	Type *Type  `protobuf:"bytes,2,opt,name=Type"`
}
type OptionalType struct {
	Elem *Type `protobuf:"bytes,1,opt,name=Elem"`
}
type Type struct {
	Optional *OptionalType `protobuf:"bytes,9,opt,name=Optional"`
	Tensor   *TensorType   `protobuf:"bytes,1,opt,name=Tensor"`
}
type TensorType struct {
	Kind  int32  `protobuf:"varint,1,opt,name=Kind"`
	Shape *Shape `protobuf:"bytes,2,opt,name=Shape"`
}
type Shape struct {
	Dims []*Dim `protobuf:"bytes,1,rep,name=Dims"`
}
type Dim struct {
	Size   *int64 `protobuf:"varint,1,opt,name=Size"`
	Symbol string `protobuf:"bytes,2,opt,name=Symbol"`
}
type Node struct {
	In     []string     `protobuf:"bytes,1,rep,name=In"`
	Out    []string     `protobuf:"bytes,2,rep,name=Out"`
	Op     string       `protobuf:"bytes,4,opt,name=Op"`
	Attr   []*Attribute `protobuf:"bytes,5,rep,name=Attr"`
	Domain string       `protobuf:"bytes,7,opt,name=Domain"`
}
type Attribute struct {
	Graph *Graph  `protobuf:"bytes,6,opt,name=Graph"`
	Name  string  `protobuf:"bytes,1,opt,name=Name"`
	F     float32 `protobuf:"fixed32,2,opt,name=F"`
	I     int64   `protobuf:"varint,3,opt,name=I"`
	T     *Tensor `protobuf:"bytes,5,opt,name=T"`
	Ints  []int64 `protobuf:"varint,8,rep,packed,name=Ints"`
	Kind  int32   `protobuf:"varint,20,opt,name=Kind"`
}
type Tensor struct {
	Strings  [][]byte  `protobuf:"bytes,6,rep,name=Strings"`
	Doubles  []float64 `protobuf:"fixed64,10,rep,packed,name=Doubles"`
	Uints    []uint64  `protobuf:"varint,11,rep,packed,name=Uints"`
	Int32s   []int32   `protobuf:"varint,5,rep,packed,name=Int32s"`
	Dims     []int64   `protobuf:"varint,1,rep,packed,name=Dims"`
	Kind     int32     `protobuf:"varint,2,opt,name=Kind"`
	Floats   []float32 `protobuf:"fixed32,4,rep,packed,name=Floats"`
	Ints     []int64   `protobuf:"varint,7,rep,packed,name=Ints"`
	Name     string    `protobuf:"bytes,8,opt,name=Name"`
	Raw      []byte    `protobuf:"bytes,9,opt,name=Raw"`
	External [][]byte  `protobuf:"bytes,13,rep,name=External"`
	Location int32     `protobuf:"varint,14,opt,name=Location"`
}
