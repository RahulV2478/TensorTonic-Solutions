# Layer Normalization

**Layer normalization** measures how each feature compares with the other features in the same sample. In this exercise, a row represents one sample and a column represents one feature. Changing a value affects the statistics of its own row, while the other rows stay independent.

## What centering removes

The rows $[1,2,3]$ and $[4,5,6]$ have means of 2 and 5. Subtracting each row’s own mean gives the same centered values.

$$
[1-2,\;2-2,\;3-2]=[-1,\;0,\;1]
$$

$$
[4-5,\;5-5,\;6-5]=[-1,\;0,\;1]
$$

The second row is the first row shifted upward by three. Centering removes that common shift while preserving the differences between features.

## How variance measures spread

The **population variance** is the average of the squared distances from the mean. All three features belong to the row being normalized, so the divisor is three.

$$
\sigma^2=\frac{(-1)^2+0^2+1^2}{3}=\frac{2}{3}
$$

Dividing each centered value by $\sqrt{\sigma^2+\varepsilon}$ expresses its distance from the mean relative to the spread of the row. With $\varepsilon=10^{-5}$, both rows give approximately

$$
[-1.2247,\;0,\;1.2247]
$$

A constant row has zero variance. The small positive value $\varepsilon$ keeps the denominator above zero, and every centered value in that row is zero.

## How scale and shift affect the result

Each column has its own learned **scale** $\gamma$ and **shift** $\beta$. These parameters are shared across rows. The scale multiplies the normalized value, and the shift moves the result up or down.

For a feature with normalized value 1.2247, a scale of 2 and a shift of −1 give approximately 1.4494. For a constant row, the final output is exactly the shift vector. Even a row with just one feature follows this rule.

## How a block shares the work

The starter code assigns one block of 256 threads to each row. A row can contain up to 4,096 features, so a block may have many more values to process than threads.

Combining partial totals into a single row statistic is a **reduction**. Every feature in a row depends on the same mean and variance. The threads therefore need a consistent set of totals before those statistics can be used.

In exact arithmetic, the mean of the squares minus the square of the mean also gives the variance. When the values are large and close together, these two quantities can round to nearly the same float32 number. Their difference can then lose much of the information about the row’s spread.