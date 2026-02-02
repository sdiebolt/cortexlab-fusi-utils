# -- Project information -----------------------------------------------------

import inspect
import operator
import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "cortexlab_fusi_utils"
copyright = "2025, Samuel Le Meur-Diebolt"
author = "Samuel Le Meur-Diebolt"
release = "0.1.0"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "numpydoc",
    "sphinx_design",
    "sphinxcontrib.bibtex",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

nitpicky = True

autosummary_generate = True
autosummary_context = {
    # Methods that should be skipped when generating the docs.
    # Class docstring should be under the instance itself and not in __init__.
    "skipmethods": ["__init__", "initialize"],
}

# -- Bibliography configuration --------------------------------------------------------

bibtex_bibfiles = ["references.bib"]

# The reST default role (used for this markup: `text`) to use for all documents.
default_role = "autolink"

# -- numpydoc configuration ------------------------------------------------------------

# Get rid of spurious warnings due to some interaction between autosummary and numpydoc.
# See https://github.com/phn/pytpm/issues/3#issuecomment-12133978 for more details
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
numpydoc_xref_aliases = {
    "path_like": ":term:`path-like <python:path-like object>`",
    "dtype_like": "numpy.typing.DTypeLike",
    "array_like": "numpy.typing.ArrayLike",
}
numpydoc_xref_ignore = {
    "optional",
    "or",
    "of",
    "x",
    "y",
    "z",
    "time",
    "volumes",
    "windows",
    "clutter_windows",
    "velocity_windows",
    "doppler_windows",
    "sections",
    "output_volumes",
    "blocks",
    "frames",
}
numpydoc_validate = True
error_ignores = {
    "GL01",  # Docstring should start in the line immediately after the quotes
    "EX01",  # No examples section found
    "ES01",  # No extended summary found
    "SA01",  # See Also section not found
}
numpydoc_validation_checks = {"all"} | error_ignores
numpydoc_validation_exclude = {
    r"\.__init__$",
    # Ignore anything that's private (e.g., starts with _)
    r"\._.*$",
}

# Once we have type hints for everything we can decide what to do with them in the
# documentation, for now numpydoc does not handle them very well so we set them not to
# appear in the description of the function
autodoc_typehints = "none"

# -- Intersphinx configuration ---------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/devdocs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "dask": ("https://docs.dask.org/en/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable/", None),
    "rich": ("https://rich.readthedocs.io/en/latest/", None),
    "napari": ("https://napari.org/stable/", None),
    "nilearn": ("https://nilearn.github.io/stable/", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"

html_static_path = ["_static"]

html_css_files = [
    "no_italic.css",  # disable italic for span classes
    "theme_layout.css",  # control layout width
]

html_title = "Cortexlab fUSI Utilities"
html_short_title = "Cortexlab fUSI Utilities"

html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/sdiebolt/cortexlab-fusi-utils",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "Contributing",
            "url": "https://github.com/sdiebolt/cortexlab-fusi-utils/blob/main/CONTRIBUTING.rst",
            "icon": "fa fa-gavel fa-fw",
        },
    ],
    "use_edit_page_button": True,
    "check_switcher": False,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
}

html_context = {
    "github_url": "https://github.com",
    "github_user": "sdiebolt",
    "github_repo": "cortexlab-fusi-utils",
    "github_version": "main",
    "doc_path": "docs/",
}


def touch_example_backreferences(app, what, name, obj, options, lines):
    # generate empty examples files, so that we don't get
    # inclusion errors if there are no examples for a class / module
    examples_path = os.path.join(app.srcdir, "api", "generated", f"{name}.examples")
    if not os.path.exists(examples_path):
        # touch file
        open(examples_path, "w").close()


def setup(app):
    app.connect("autodoc-process-docstring", touch_example_backreferences)


# The following is used by sphinx.ext.linkcode to provide links to github.
def linkcode_resolve(domain, info):
    if domain != "py":
        return None
    if not info["module"]:
        return None

    revision = "main"
    package = "cortexlab_fusi_utils"
    url_fmt = (
        "https://github.com/sdiebolt/cortexlab-fusi-utils/blob/{revision}/"
        "src/{package}/{path}#L{lineno}"
    )

    class_name = info["fullname"].split(".")[0]
    module = __import__(info["module"], fromlist=[class_name])
    try:
        obj = operator.attrgetter(info["fullname"])(module)
    except AttributeError:
        # Skip if the attribute doesn't exist (e.g., instance attributes).
        return None
    # Unwrap the object to get the correct source file in case that is wrapped by a
    # decorator.
    obj = inspect.unwrap(obj)

    # Skip linking for attributes (instance variables), only link to callables and
    # classes.
    if not (callable(obj) or inspect.isclass(obj)):
        return None

    try:
        fn = inspect.getsourcefile(obj)
    except Exception:
        fn = None
    if not fn:
        return

    # We don't include filenames from outside this package's tree.
    if os.path.dirname(__import__(package).__file__) not in fn:
        return

    # Get filepath relative to package root (will be the same in github).
    fn = os.path.relpath(fn, start=os.path.dirname(__import__(package).__file__))
    try:
        # If possible, we want to get the permalink of the object.
        lineno = inspect.getsourcelines(obj)[1]
    except Exception:
        lineno = ""
    return url_fmt.format(revision=revision, package=package, path=fn, lineno=lineno)
