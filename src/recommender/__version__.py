"""
Single source of truth for the package version.

Semantic versioning is used (MAJOR.MINOR.PATCH). The build system reads
this file so that the version is never duplicated in multiple places.
"""

# The version string is a plain constant. It is imported by __init__.py,
# by the CI pipeline for tagging Docker images, and by the API so that
# responses can report which model/service version served the request.
__version__ = "1.0.0"