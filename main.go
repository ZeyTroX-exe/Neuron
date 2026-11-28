package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

type Neuron struct {
	weights []float64
	bias    float64
	lr      float64
}

type Network struct {
	hidden []Neuron
	out    []Neuron
}

func NewNeuron(lr float64) *Neuron {
	return &Neuron{lr: lr}
}

func NewNetwork(size int, lr float64, outsize int) *Network {
	net := &Network{}
	net.hidden = make([]Neuron, size)
	for i := range net.hidden {
		net.hidden[i] = *NewNeuron(lr)
	}

	net.out = make([]Neuron, outsize)
	for i := range net.out {
		net.out[i] = *NewNeuron(lr)
	}

	return net
}

func softmax(in []float64) []float64 {
	out := make([]float64, len(in))

	max := in[0]
	for _, v := range in {
		if v > max {
			max = v
		}
	}

	sum := 0.0
	for i, v := range in {
		out[i] = math.Exp(v - max)
		sum += out[i]
	}

	for i := range out {
		out[i] /= sum
	}

	return out
}

func (n *Network) Predict(input []float64) int {
	forward := make([]float64, len(n.hidden))
	for h := range n.hidden {
		forward[h] = math.Max(0, n.hidden[h].Predict(input))
	}

	guesses := make([]float64, len(n.out))
	for o := range n.out {
		guesses[o] = n.out[o].Predict(forward)
	}

	guesses = softmax(guesses)

	best := 0
	for g := range guesses {
		if guesses[best] < guesses[g] {
			best = g
		}
	}

	return best
}

func (n *Network) Train(input []float64, targetIndex int) {
	forward := make([]float64, len(n.hidden))
	for h := range n.hidden {
		forward[h] = math.Max(0, n.hidden[h].Predict(input))
	}

	guesses := make([]float64, len(n.out))
	for o := range n.out {
		guesses[o] = n.out[o].Predict(forward)
	}

	guesses = softmax(guesses)
	errs := make([]float64, len(n.hidden))

	for guess := range guesses {
		exp := 0.0
		if guess == targetIndex {
			exp = 1.0
		}

		err := exp - guesses[guess]
		for w := range n.hidden {
			errs[w] += n.out[guess].weights[w] * err
		}

		n.out[guess].Adjust(err, forward)
	}

	for err := range errs {
		if forward[err] > 0 {
			n.hidden[err].Adjust(errs[err], input)
		}
	}
}

func (n *Neuron) Predict(input []float64) float64 {
	if n.weights == nil {
		n.weights = make([]float64, len(input))
		for i := range input {
			n.weights[i] = rand.Float64()
		}
	}

	out := n.bias
	for i := range input {
		out += n.weights[i] * input[i]
	}
	return out
}

func (n *Neuron) Adjust(err float64, input []float64) {
	for w := range n.weights {
		n.weights[w] += err * n.lr * input[w]
	}
	n.bias += err * n.lr
}

func main() {
	vocab := map[string]int{
		"the":       0,
		"sun":       1,
		"is":        2,
		"bright":    3,
		"sky":       4,
		"blue":      5,
		"grass":     6,
		"green":     7,
		"hot":       8,
		"water":     9,
		"important": 10,
		"plants":    11,
		"need":      12,
		"are":       13,
	}

	text := []string{
		"the sun is bright",
		"the sky is blue",
		"the grass is green",
		"the sun is hot",
		"the water is important",
		"the plants need water",
		"the sky is bright",
		"the plants are green",
	}

	net := NewNetwork(8, 0.01, len(vocab))

	for range 500 {
		for i := range text {
			tokenized := []float64{}
			for _, word := range strings.Split(text[i], " ")[:3] {
				tokenized = append(tokenized, float64(vocab[word]))
			}

			net.Train(tokenized, vocab[strings.Split(text[i], " ")[3]])
		}

	}

	g := net.Predict([]float64{0, 1, 2})
	for k, v := range vocab {
		if g == v {
			fmt.Println(k)
		}
	}

}
