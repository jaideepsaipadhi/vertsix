# The app

The page of vertsix.com in a window of its own, for Windows, macOS and Linux. All
of it is inside; it needs no network and asks for none. The samples are the page's
own, by the same code.

    npm ci
    npm start             # try it
    npm run pack          # installers for this system, in dist/

`vertsix --self-test` draws three samples whose heights are known (`known.json`)
and compares; `.github/workflows/build.yml` runs it on all three systems. The
version is that of `pyproject.toml`, and building stops if they differ.
