Native programs can now use signed arbitrary-precision integers, growable
Unicode text, pairs, optional values, and insertion-ordered maps and sets.
Import the modules `math::bigint`, `str::text`, `collections::products` and
`collections::flat_map`. Products, optional values, map entries and set
members require word-sized fields. Release shared allocations once after
the last use of all aliases.
