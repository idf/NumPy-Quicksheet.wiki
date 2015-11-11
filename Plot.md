# Function Plot
```python
def plot_func(self, f, label="", start=-4, end=4, rate=1000):
    plt.figure("f vs x")
    plt.ylabel("f")
    plt.xlabel("x")
    x = np.linspace(start, end, rate)
    curve, = plt.plot(x, f(x), label=label)
    self.curves.append(curve)
```