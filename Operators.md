Dot product (return a matrix/array) and vector product (return a single value)
```python
np.dot(w.T, X[:, [t]])  # return array
np.vdot(w, X[:, [t]])  # return scalar value
```


# Style
## Suffix
```py
X.mean(axis=0)  # np.mean(X, axis=0)
X.sum(axis=0)
X.dot(Y)

# However, element-wise must be np.xxx
np.divide(X, 2)
```