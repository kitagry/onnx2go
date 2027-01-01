//go:build e5

package main

const miniLM = false
const maxLength = 512
const tokenizerHash = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
const vocabSize = 250002
const queryPrefix, docPrefix = "query: ", "passage: "
const startID, endID, padID = 0, 2, 1
