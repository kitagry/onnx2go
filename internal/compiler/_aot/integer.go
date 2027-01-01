package model

import "encoding/binary"

func integers(raw []byte) []int64 {
	data := make([]int64, len(raw)/8)
	for i := range data {
		data[i] = int64(binary.LittleEndian.Uint64(raw[8*i:]))
	}
	return data
}
