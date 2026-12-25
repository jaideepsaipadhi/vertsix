# The app

The page of vertsix.com in a window of its own, for Windows, macOS and Linux. All
of it is inside; it needs no network and asks for none. The samples are the page's
own, by the same code, but faster: `engine/engine.c` is the C samplers as a program
of its own, which uses all of the processor's vectors, and the page's workers ask it
(`engine.js`). Without it they draw the same samples themselves.

    pip install ziglang==0.17.1
    python ../tools/native.py --engine      # builds it, for every system

    npm ci
    npm start             # try it
    npm run pack          # installers for this system, in dist/

`vertsix --self-test` draws three samples whose heights are known (`known.json`)
and an
average and compares, stops one, and takes the engine away in the middle of another; `.github/workflows/build.yml` runs it on all three systems. The
version is that of `pyproject.toml`, and building stops if they differ.
