package compiler

func (m matcher) bertEmbeddings(k string) []string {
	sum, pos := m.two(k, "Add")
	word, typ := m.two(sum, "Add")
	w, id := m.two(word, "Gather")
	same(id, "input_ids")
	t, id := m.two(typ, "Gather")
	same(id, "token_type_ids")
	p, slice := m.two(pos, "Gather")
	v := m.op(slice, "Slice", 5)
	table := m.tensor(v[0], 7, 1, 512)
	for i := range 512 {
		check(table.integer(i) == int64(i), "invalid positions")
	}
	m.ints(v[1], 0)
	m.ints(v[3], 1)
	m.ints(v[4], 1)
	same(m.dim(m.unsqueezeZero(v[2]), 1), "input_ids")
	words := m.Constants[w]
	check(words != nil && len(words.Dims) == 2 && words.Dims[0] > 0, "invalid word embedding table %q", w)
	return []string{m.weight(w, words.Dims[0], 384), m.weight(t, 2, 384), m.weight(p, 512, 384)}
}
