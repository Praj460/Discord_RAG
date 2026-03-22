# Python FAQ

## What is a virtual environment?
A virtual environment is an isolated Python installation that lets you manage dependencies per-project. Create one with `python -m venv .venv` and activate it with `source .venv/bin/activate` (Linux/Mac) or `.venv\Scripts\activate` (Windows). This prevents version conflicts between projects.

## How do list comprehensions work?
List comprehensions provide a concise way to create lists. The syntax is `[expression for item in iterable if condition]`. For example, `[x**2 for x in range(10) if x % 2 == 0]` gives you squares of even numbers. They're faster than equivalent for-loops because they're optimized at the C level in CPython.

## What is the GIL?
The Global Interpreter Lock (GIL) is a mutex in CPython that allows only one thread to execute Python bytecode at a time. This means CPU-bound multi-threaded programs don't achieve true parallelism. Use `multiprocessing` for CPU-bound tasks or `asyncio` for I/O-bound tasks to work around the GIL.

## How does garbage collection work in Python?
Python uses reference counting as its primary garbage collection mechanism. Each object tracks how many references point to it. When the count drops to zero, the object is immediately freed. A cyclic garbage collector handles reference cycles that reference counting alone cannot resolve.