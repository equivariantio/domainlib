from domainlib.registry import ClassRegistry
from domainlib.renderer import Renderer

renderer_map = ClassRegistry("domainlib.renderers", Renderer, {})
