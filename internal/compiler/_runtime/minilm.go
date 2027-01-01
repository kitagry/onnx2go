//go:build minilm

package main

const miniLM = true
const maxLength = 128
const tokenizerHash = "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"
const vocabSize = 250002
const queryPrefix, docPrefix = "", ""
const startID, endID, padID = 0, 2, 1
