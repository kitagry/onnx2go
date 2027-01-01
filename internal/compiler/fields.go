package compiler

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

func fieldNames(names []string) []string {
	used := map[string]bool{}
	var fields []string
	for _, name := range names {
		var b strings.Builder
		upper := true
		for _, r := range name {
			if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
				upper = true
				continue
			}
			if upper {
				r = unicode.ToUpper(r)
				upper = false
			}
			if b.Len() == 0 && !unicode.IsUpper(r) {
				b.WriteString("Value")
			}
			b.WriteRune(r)
		}
		if b.Len() == 0 {
			b.WriteString("Value")
		}
		base := b.String()
		field := base
		for i := 2; used[field]; i++ {
			field = base + strconv.Itoa(i)
		}
		used[field] = true
		fields = append(fields, field)
	}
	return fields
}

func matrixAPI(code *strings.Builder, p *Plan) {
	inputs, outputs := fieldNames(p.Inputs), fieldNames(p.Outputs)
	if p.ImageInput != "" {
		inputs = fieldNames([]string{p.ImageInput})
		code.WriteString("type Image struct { Shape []int; Data []float32 }\n")
	}
	code.WriteString("type Input struct{\n")
	for i, k := range p.Inputs {
		typ := "Tensor"
		if p.ImageInput != "" {
			typ = "Image"
		}
		if p.Optional[k] || p.Defaults[k] != nil {
			typ = "*Tensor"
		}
		fmt.Fprintf(code, "%s %s\n", inputs[i], typ)
	}
	code.WriteString("}\ntype Output struct{\n")
	for _, name := range outputs {
		fmt.Fprintf(code, "%s Tensor\n", name)
	}
	code.WriteString(`}
func (p Program) Run(ctx context.Context,in Input)(Output,error){
 if err:=ctx.Err();err!=nil{return Output{},err}
 inputs:=map[string]Tensor{}
`)
	for i, k := range p.Inputs {
		if p.ImageInput != "" {
			dims := p.Shapes[p.ImageInput]
			fmt.Fprintf(code, `image:=in.%s
 d:=image.Shape
 if len(d)!=4 || d[1]!=%s || d[2]!=%s || d[3]!=%s {return Output{},fmt.Errorf("invalid image shape")}
 inputs[%q]=Tensor{Rows:d[0],Cols:%s,Data:image.Data}
 `, inputs[i], dims[1], dims[2], dims[3], k, p.Shapes[k][1])
		} else if p.Optional[k] || p.Defaults[k] != nil {
			fmt.Fprintf(code, "if in.%s!=nil{inputs[%q]=*in.%s}\n", inputs[i], k, inputs[i])
		} else {
			fmt.Fprintf(code, "inputs[%q]=in.%s\n", k, inputs[i])
		}
	}
	code.WriteString("out,err:=p.run(ctx,inputs);if err!=nil{return Output{},err};return Output{")
	for i, k := range p.Outputs {
		fmt.Fprintf(code, "%s:out[%q],", outputs[i], k)
	}
	code.WriteString("},nil}\n")
}
