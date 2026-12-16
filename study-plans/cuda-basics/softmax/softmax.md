# Softmax

A classifier produces one score for each possible class. These scores, often called **logits**, can be negative or positive and can have any total. **Softmax** converts them into probabilities that sum to one across the entire vector.

## Why the scores depend on each other

For two classes with equal scores, each class receives half the probability. Adding a third class with the same score changes both earlier probabilities, even though their scores stayed the same.

| Scores | Softmax probabilities |
|---|---|
| [0, 0] | [0.5, 0.5] |
| [0, 0, 0] | [⅓, ⅓, ⅓] |

With sigmoid, each of those zero scores would still produce 0.5. Softmax treats the classes as alternatives that share a fixed total of one.

## From scores to probabilities

The exponential turns each score into a positive weight. Dividing a weight by the sum of all the weights gives its share of the total.

$$
p_i=\frac{e^{x_i}}{\sum_{j=0}^{N-1}e^{x_j}}
$$

Here $N$ is the number of classes, $x_i$ is the score for class $i$, and $p_i$ is its probability. The index $j$ runs over every class, including class $i$.

The table shows rounded values for three scores.

| Score | Weight | Probability |
|---|---|---|
| 0 | 1.000 | 0.090 |
| 1 | 2.718 | 0.245 |
| 2 | 7.389 | 0.665 |

The weights total about 11.107. The last class receives about two thirds of the probability because its weight accounts for that share of the total.

## Why large scores can give the same probabilities

The scores [1000, 1001, 1002] have the same gaps as [0, 1, 2]. Adding a constant $c$ to every score multiplies every weight by the same factor.

$$
e^{x_i+c}=e^c e^{x_i}
$$

That factor cancels when each weight is divided by the total. Both vectors therefore give the same probabilities, even though the exponentials of the larger scores overflow in float32.

A useful reference point is the largest score in the vector. Measured relative to that score, the three values are [−2, −1, 0]. The largest exponential is now one, and at least one weight remains nonzero even if very small weights round down to zero.

## What the threads need to share

A **reduction** combines many values into one. Finding the largest score and adding up the weights are both reductions. Each combines a whole vector into a single value that many threads need.

A block of threads can use **shared memory** to exchange partial results. If one thread reads a partial sum before another thread finishes writing it, the total can be incomplete. **Synchronization** lets the threads agree on when those partial results are ready to use.

## Why a block boundary matters

Shared memory belongs to one block, and a block-level barrier only coordinates threads in that block. A result computed from part of the vector may still be missing contributions from other blocks.

For example, if two blocks each normalize their own half of a vector, each half sums to one. The complete output then sums to two. Every output probability must use the same total across all $N$ scores.