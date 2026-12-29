from kplot import plot

def f(x): return x

if __name__ == "__main__":
  plt = plot(
    f,
    (-5, 5, 500),
    (-5, 5, 500)
  )
  plt.show()