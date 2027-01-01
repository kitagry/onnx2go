package model

const maxRetainedFloats = 1 << 22

func (w *workspace) release(x Tensor) {
	if len(x.Data) < minBufferSize || cap(x.Data) > maxRetainedFloats-w.retained {
		return
	}
	for i, d := range &w.free {
		if d == nil {
			w.free[i] = x.Data
			w.retained += cap(x.Data)
			return
		}
	}
}
