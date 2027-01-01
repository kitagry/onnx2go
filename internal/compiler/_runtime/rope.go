package main

import "math"

// Eigen 5.0.1's float32 Sin/Cos coefficients require rounding each product before addition.
func rotaryAngles(theta float32) (float32, float32) {
	quadrant := float32(math.RoundToEven(float64(theta * float32(2/math.Pi))))
	x := theta
	for _, term := range [...]float32{1.5703125, .000483989715576171875, -1.62865035e-7, -5.56443155e-11} {
		x -= float32(quadrant * term)
	}
	square := x * x
	cosine := polynomial(square, 2.4372266e-5, -.001388652, .04166662, -.5, 1)
	sine := x + float32(x*(square*polynomial(square, -.00019592341, .008332687, -.16666662)))
	switch int(quadrant) & 3 {
	case 1:
		return cosine, -sine
	case 2:
		return -sine, -cosine
	case 3:
		return -cosine, sine
	default:
		return sine, cosine
	}
}

func polynomial(x float32, coefficients ...float32) float32 {
	value := coefficients[0]
	for _, c := range coefficients[1:] {
		value = float32(value*x) + c
	}
	return value
}
