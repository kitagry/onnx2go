package model

import "context"

func loopRows(ctx context.Context, trip, starts, ends, ids IntTensor, table Tensor, declared int, scan []int, dims map[int]int, allowEmpty bool) (Tensor, error) {
	if err := ctx.Err(); err != nil {
		return Tensor{}, err
	}
	require(len(trip.Shape) == 0 && len(trip.Data) == 1 && len(starts.Shape) == 1 && len(ends.Shape) == 1 && len(ids.Shape) == 1 && (len(ids.Data) > 0 || allowEmpty) && len(table.Shape) == 2, "invalid Loop inputs")
	count := trip.Data[0]
	rows, width := int64(table.Shape[0]), table.Shape[1]
	matches := func(d int, n int64) bool {
		if d < 0 {
			d = dims[d]
		}
		return d == 0 || int64(d) == n
	}
	require(matches(declared, int64(width)), "Loop scan width mismatch")
	if scan != nil {
		require(len(scan) == 2 && matches(scan[0], count) && matches(scan[1], int64(width)), "Loop scan shape mismatch")
		if scan[0] < 0 && (scan[0] == scan[1] || scan[0] == declared) {
			require(count == int64(width), "Loop scan shape mismatch")
		}
	}
	require(count > 0 && count <= int64(len(starts.Data)) && count <= int64(len(ends.Data)) && width > 0 && count <= (1<<30)/int64(width), "invalid Loop bounds")
	for i := range int(count) {
		if err := ctx.Err(); err != nil {
			return Tensor{}, err
		}
		lo, hi := starts.Data[i], ends.Data[i]
		require(0 <= lo && lo <= hi && hi <= int64(len(ids.Data)), "invalid Loop interval")
	}
	for i := range int(count) {
		if err := ctx.Err(); err != nil {
			return Tensor{}, err
		}
		for j, id := range ids.Data[starts.Data[i]:ends.Data[i]] {
			if j > 0 && j%4096 == 0 {
				if err := ctx.Err(); err != nil {
					return Tensor{}, err
				}
			}
			require(-rows <= id && id < rows, "Loop index out of range")
		}
	}
	if err := ctx.Err(); err != nil {
		return Tensor{}, err
	}
	y := allocate[float32]([]int{int(count), width})
	for i := range int(count) {
		if err := ctx.Err(); err != nil {
			return Tensor{}, err
		}
		lo, hi := starts.Data[i], ends.Data[i]
		if lo == hi {
			continue
		}
		dst := y.Data[i*width:][:width]
		for _, id := range ids.Data[lo:hi] {
			if id < 0 {
				id += rows
			}
			src := table.Data[int(id)*width:][:width]
			for start := 0; start < width; start += 4096 {
				if err := ctx.Err(); err != nil {
					return Tensor{}, err
				}
				for j := start; j < min(start+4096, width); j++ {
					dst[j] += src[j]
				}
			}
		}
		for start := 0; start < width; start += 4096 {
			if err := ctx.Err(); err != nil {
				return Tensor{}, err
			}
			for j := start; j < min(start+4096, width); j++ {
				dst[j] /= float32(hi - lo)
			}
		}
	}
	return y, nil
}
