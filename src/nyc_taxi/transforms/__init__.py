"""Pure ``DataFrame -> DataFrame`` transformations.

No table reads, no table writes, no ``display()``. Every function here takes
DataFrames and returns DataFrames, which is what lets the whole pipeline be
exercised by pytest against in-memory fixtures.
"""
