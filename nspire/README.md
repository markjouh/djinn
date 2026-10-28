# Djinn on the TI-Nspire

The same engine as `firmware/game.h`, as a Lua program for the TI-Nspire CX / CX II (API level 2.0).

The djinn is a shapeshifting blob, and the screen shows what it's thinking, all read off the live posterior:

- **The pile**: one little blob for every half bit of uncertainty left (22 at the start). An answer that halves the possibilities pops two off the top; answers that undo its progress drop some back on.
- **"~N things left"**: the posterior's perplexity, how many equally likely things it is still worth, with a cold-to-hot meter beside it. The djinn itself warms from blue to orange as it closes in.
- **"÷4"**: how much the last answer cut the possibilities by (or "×3" in pink when they grew back).
- **Reactions**: it jumps with "!!" when an answer knocks out its favourites, says "Oh!" to answers it gave under 20% odds, and bounces when one answer narrows things four-fold.
- **Shapes**: a soft square while it asks, a cloud while it thinks, a peak when surprised, a diamond when it guesses, round when it wins, a puddle when it loses.
- **The end screen**: a bar per move showing how fast it narrowed things down.

- `djinn.lua` -- the program: engine and UI, with a `--@DATA@--` placeholder for the data
- `build.py` -- fills in the data from `firmware/matrix.h` and writes `build/djinn.lua`
- `upload/` -- `nspire-put`, a small USB uploader on [libnspire](https://crates.io/crates/libnspire) (the library behind n-link)

## Build

Prerequisites on macOS: `brew install luajit libusb pkgconf`, plus Rust (`rustup`).

```
python3 nspire/build.py
```

This writes `nspire/build/djinn.lua` (928 KB). Each cell's P(yes) is quantized to one of 64 log-odds levels, one character per cell, one string per object. The build also runs the program under LuaJIT to precompute the opening book: the question for every yes/no path up to 10 answers (2,047 entries). Those first searches over every object are the slow ones, so the calculator never runs them. Rebuild whenever `firmware/matrix.h` changes.

Package it with [Luna](https://github.com/ndless-nspire/Luna) (built at `a9924a9`; needs zlib, which macOS has):

```
git clone https://github.com/ndless-nspire/Luna && make -C Luna
Luna/luna nspire/build/djinn.lua nspire/build/djinn.tns
```

`djinn.tns` is about 374 KB.

## Upload

Build the uploader once:

```
cd nspire/upload && PKG_CONFIG_PATH=/opt/homebrew/lib/pkgconfig cargo build --release
```

Plug in the calculator (switched on, with the TI-Nspire desktop software closed, since it holds the USB connection) and upload to My Documents:

```
nspire/upload/target/release/nspire-put put nspire/build/djinn.tns /
```

It also has `nspire-put ls DIR` and `nspire-put info`. If djinn is open on the calculator, close it without saving before uploading a new build, so the old copy isn't saved over the new one.

## Play

Open `djinn` from My Documents. Keys: Y yes, N no, S (or ?) skip, U undo, Enter new game, Esc back to the title screen.

Past the opening book, the search only scores the objects that hold 99.9% of the posterior, and it runs in slices between animation frames, so the genie keeps moving while it thinks.
