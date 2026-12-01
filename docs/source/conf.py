project = "RBench"
author = "RBench Contributors"
copyright = "2026, RBench Contributors"
language = "zh_CN"
extensions = ["myst_parser", "sphinxcontrib.mermaid"]
source_suffix = {".md": "markdown"}
myst_fence_as_directive = ["mermaid"]
myst_heading_anchors = 4
exclude_patterns = []
html_theme = "pydata_sphinx_theme"
html_title = "RBench 开发文档"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_sidebars = {"**": ["search-field.html", "sidebar-navigation.html"]}
html_css_files = ["docs.css"]
html_theme_options = {
    "navigation_depth": 2,
    "show_toc_level": 2,
    "navbar_center": [],
    "primary_sidebar_end": [],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/Elessar123/RBench/tree/feat/Isaac",
            "icon": "fa-brands fa-github",
        }
    ],
}
html_context = {"default_mode": "light"}
html_show_sourcelink = True
html_copy_source = True
mermaid_version = "11.2.0"
mermaid_init_config = {
    "startOnLoad": True,
    "theme": "neutral",
    "securityLevel": "strict",
    "fontFamily": "Microsoft YaHei, Noto Sans CJK SC, sans-serif",
    "flowchart": {"useMaxWidth": True},
}
