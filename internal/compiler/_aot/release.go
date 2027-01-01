package model

const maxRetainedFloats = 1 << 22

func (w *workspace) release(x Tensor) {
	if len(x.Data) < minBufferSize || cap(x.Data) > maxRetainedFloats-w.retained {
		return
	}
	if w.free == nil {
		w.free = make(map[int][][]float32)
	}
	n := cap(x.Data)
	w.free[n] = append(w.free[n], x.Data)
	w.retained += n
}
