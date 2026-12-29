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
- [ ] Refactor to remove certain dead/broken code
- [ ] Fix known bugs
  - [x] Angle for some reason goes clockwise instead of counterclockwise
  - [ ] Quantization is just completely broken
  - [ ] A lot of hacks are being used to hold this thing together
  - [ ] Documentation is not updated