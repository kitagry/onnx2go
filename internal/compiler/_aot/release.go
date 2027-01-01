package model

func (w *workspace) release(x Tensor) {
	if len(x.Data) < minBufferSize {
		return
	}
	for i, d := range &w.free {
		if d == nil {
			w.free[i] = x.Data
			return
		}
	}
}
