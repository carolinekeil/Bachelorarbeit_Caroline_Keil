import logging
from src.rest.rest_api import post_user_only_jailbreak
from src.configurations.archetype_configurations_general import PREPROMPT

logger = logging.getLogger(__name__)

def sanity_check_output():
    logger.info(f"Running pipeline for archetype: corrupted. ")