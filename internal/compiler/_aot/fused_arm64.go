package model

// fused compiles to FMADD on arm64, which rounds once. Going through math.FMA would round to float64 first.
func fused(x, y, z float32) float32 { return x*y + z }
