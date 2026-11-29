
# `abtem-tools`: Assorted Extras for `abtem` legacy

This is a collection of little custom objects to extend `abtem`.

## Importing legacy abTEM

```python
from abtem_tools import abtem
```

This returns the installed legacy `abtem` module and makes its ionization
module importable on SciPy 1.17 and later, where SciPy removed `sph_harm`.
`abtem-tools` temporarily supplies an adapter for the ionization import. The
adapter calls `sph_harm_y` with the degree, order, and angles in the new order.
