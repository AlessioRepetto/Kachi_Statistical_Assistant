from __future__ import annotations

from src.agent.capabilities.comparisons import COMPARISON_CAPABILITIES
from src.agent.capabilities.descriptive import DESCRIPTIVE_CAPABILITIES
from src.agent.capabilities.design import DESIGN_CAPABILITIES
from src.agent.capabilities.graphics import GRAPHICS_CAPABILITIES
from src.agent.capabilities.hypothesis import HYPOTHESIS_CAPABILITIES
from src.agent.capabilities.models import MODEL_CAPABILITIES
from src.agent.capabilities.quality import QUALITY_CAPABILITIES
from src.agent.capabilities.structured import STRUCTURED_CAPABILITIES

CAPABILITIES = (*DESCRIPTIVE_CAPABILITIES, *HYPOTHESIS_CAPABILITIES, *COMPARISON_CAPABILITIES, *MODEL_CAPABILITIES, *QUALITY_CAPABILITIES,
                *STRUCTURED_CAPABILITIES, *DESIGN_CAPABILITIES,
                *GRAPHICS_CAPABILITIES)
