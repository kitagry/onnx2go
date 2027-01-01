package model

func cast[T, U scalar](x tensor[U]) tensor[T] {
	y := allocate[T](x.Shape)
	for i, v := range x.Data {
		var f float32
		var n int64
		var b bool
		switch z := any(v).(type) {
		case int64:
			n = z
			f = float32(z)
			b = z != 0
		case float32:
			n = int64(z)
			f = z
			b = z != 0
		case bool:
			b = z
			if b {
				n = 1
				f = 1
			}
		}
		switch dst := any(&y.Data[i]).(type) {
		case *float32:
			*dst = f
		case *int64:
			*dst = n
		case *bool:
			*dst = b
		}
	}
	return y
}
