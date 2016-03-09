# Function Plot
```py
def plot_func(self, f, label="", start=-4, end=4, rate=1000):
    plt.figure("f vs x")
    plt.ylabel("f")
    plt.xlabel("x")
    x = np.linspace(start, end, rate)
    curve, = plt.plot(x, f(x), label=label)
    self.curves.append(curve)
```

# Mesh Grid
```py
def plot_vote(self, ws, sz=100):
    nx, ny = (sz, sz)
    x = np.linspace(0, 11, nx)
    y = np.linspace(0, 11, ny)
    xv, yv = np.meshgrid(x, y)
    grid = np.zeros((nx, ny, 3))
    self.logger.info("Plotting line")
    for i in xrange(nx):
        for j in xrange(ny):
            pt = np.array([1, xv[i, j], yv[i, j]])
            grid[i, j] = pt

    f = lambda x: self.predict_vote(ws, x)[0]
    predict = np.apply_along_axis(f, 2, grid)  # 3 axes: (nx, ny, 3)
    plt.contour(x, y, predict, colors="b")
    plt.show()
```
