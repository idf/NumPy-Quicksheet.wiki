# Tensor
The `np.array` and `np.ndarray` are [tensor](https://en.wikipedia.org/wiki/Tensor).

# Array 
Simple access will reduce the dimension
```python
test = numpy.array([[1, 2], [3, 4], [5, 6]])
>>> test[:,0]
array([1, 3, 5])

>>> test[1,:]
array([3, 4])

>>> test[:,[0]]
array([[1],
       [3],
       [5]])
```