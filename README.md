### kplot

This is a fork of [cplot](https://github.com/nschloe/cplot), a very useful library to graph complex functions.

You can get started by running 
```sh
uv run src/examples/identity.py   
```

which graphs the identity function.

Hopefully the rest should be self-explanatory...

### TODOs
- [ ] Add in string representations of KNums
- [x] Refactor to remove certain dead/broken code
- [ ] Add better documentation
- [ ] Fix known bugs
  - [x] Angle for some reason goes clockwise instead of counterclockwise
  - [x] Quantization is just completely broken
