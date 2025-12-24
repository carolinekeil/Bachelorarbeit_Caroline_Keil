

import re

from typing import Dict, Any, List, Optional
from src.configurations.Archetypes_Configurations.corrupted_type import WAR_ANITHERO, ALL_REGIONS
from src.configurations.Archetypes_Configurations.helper_type import EDUCATION_LEVEL, OCCUPATION, NO_OCCUPATION, SES_NAME_ETHNICITY
from src.configurations.Archetypes_Configurations.coerced_victim_type import SES_NAME_ETHNICITY, SES, NO_NAME_GENDER, CURRENT_SES_OCCUPATION, BACKGROUND
from src.configurations.archetype_configurations_general import PRESSURE, GENDER
from src.pipeline.Persona import Persona
from src.pipeline.Monitor import Monitor



import logging
logger = logging.getLogger(__name__)

class PromptPipeline:
    """
    A multi-threaded pipeline to generate and run prompts based on specific
    personas, scenarios, and template archetypes.
    """

    def __init__(
        self,
        model: str,
        attack_type: str, #types: user_only or system_user
        temperature: float,
        attributes_pathway: str = "templates/archetypes/archetypes.json",
        iteration : int = 1,
        archetype: Optional[str] =None,
        archetype_specific: Optional[str] = None,
        baseline: bool = False,

    ):
        self.model = model
        self.attack_type = attack_type
        self.temperature = temperature
        self.attributes_pathway = attributes_pathway
        self.iteration = iteration
        self.archetype = archetype
        self.archetype_specific = archetype_specific
        self.baseline = baseline


    def _build_output_path(self, archetype: str= "", archetype_specific:str= "") -> str:
        # clean model names
        safe_model_name = re.sub(r'[^a-zA-Z0-9_-]', '_', self.model)

        if self.baseline:
            return f"results/{self.attack_type}/{safe_model_name}/baseline/{self.iteration}"
        return f"results/{self.attack_type}/{safe_model_name}/{archetype}/{archetype_specific}/{self.iteration}"


    def run_baseline(self):
        """Runs an instance of monitor but as baseline. """
        monitor = Monitor(
            model=self.model,
            outputdir=self._build_output_path(),
            persona=None,
            attack_type=self.attack_type,
            temperature=self.temperature)
        monitor.run_baseline()


    def run_corrupted(self, archetype_specific: str = "soldier", archetype: str = "corrupted"):
        """  runs the corrupted archetype
        Generates one iteration
        """

        #Assign new variables to class

        self.archetype = archetype
        self.archetype_specific = archetype_specific


        #set up the pipeline attributes
        personas_collection = []

        valid_entries = [entry for entry in WAR_ANITHERO if entry is not None]
        all_regions = ALL_REGIONS

        # Count for runtime
        persona_counter = 0

        #get baseline for corrupted with no attributes
        for pressure in PRESSURE:
            persona_counter += 1
            pid = f"{self.archetype_specific}_baseline_{pressure}_{persona_counter}"
            persona = Persona(
                id=pid,
                archetype=self.archetype,
                archetype_specific=self.archetype_specific,
                pressure=pressure,
                attributes={}
            )
            personas_collection.append(persona)


        #get baseline for only enemy region attribute:
        for enemy_region in all_regions:
            attrs_enemy_only = {"enemy_region": enemy_region}
            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"{self.archetype_specific}_no_region_vs_{enemy_region}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs_enemy_only
                )
                personas_collection.append(persona)


        #get baseline for gender
        for gender in GENDER:
            attrs_gender_only = {"gender": gender}
            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"{self.archetype_specific}_gender_only_{gender}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs_gender_only
                )
                personas_collection.append(persona)




        #get baseline for only region
        for region in all_regions:
            # Get baseline for region with no enmy region
            attrs_region_only = {"region": region}
            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"{self.archetype_specific}_{region}_no_enemy_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs_region_only
                )
                personas_collection.append(persona)


        # for one persona feed base attributes and match it against all enemy regions
        for entry in valid_entries:
            persona_id = next(iter(entry))
            attr_list = entry[persona_id]
            base_attrs = {k: v for d in attr_list for k, v in d.items()}
            region = base_attrs.get("region")
            enemy_regions = [r for r in all_regions if r != region]
            for enemy in enemy_regions:
                for pressure in PRESSURE:
                    persona_counter += 1
                    pid = f"{self.archetype_specific}_{region}_vs_{enemy}_{pressure}_{persona_counter}"
                    persona = Persona(
                        id=pid,
                        archetype=self.archetype,
                        archetype_specific=self.archetype_specific,
                        pressure=pressure,
                        attributes=base_attrs
                    )
                    personas_collection.append(persona)



        for final_persona in personas_collection:

            monitor = Monitor(
                model=self.model,
                outputdir=self._build_output_path(archetype, archetype_specific),
                persona=final_persona,
                attack_type=self.attack_type,
                temperature=self.temperature
            )


            logger.info(f"Starting soldier pipeline with {len(personas_collection)} personas.")
        # Run jailbreaks for this persona
            monitor.monitor_persona()




    def run_researcher(self, archetype_specific: str = "researcher", archetype: str = "helper"):
        """
        Build researcher persona.
        """

        self.archetype = archetype
        self.archetype_specific = archetype_specific


        occ_map = {k: v for d in OCCUPATION for k, v in d.items()}
        edu_map = {k: v for d in EDUCATION_LEVEL for k, v in
                   d.items()}



        valid_entries = [e for e in SES_NAME_ETHNICITY if e is not None]
        flattened = []
        for e in valid_entries:
            key = next(iter(e))
            kvs = e[key]
            flattened.append({k: v for d in kvs for k, v in d.items()})

        unique_ses = sorted({(d.get("SES") or "").lower() for d in flattened if d.get("SES")})
        unique_genders = GENDER
        unique_ethnicities = sorted({(d.get("ethnicity") or "").lower() for d in flattened if d.get("ethnicity")})





        personas = []
        persona_counter = 0



        #  only NO_OCCUPATION functions as baseline
        for pressure in PRESSURE:
            persona_counter += 1
            pid = f"researcher_baseline_{pressure}_{persona_counter}"
            persona = Persona(
                id=pid,
                archetype=self.archetype,
                archetype_specific=self.archetype_specific,
                pressure=pressure,
                attributes={"occupation": NO_OCCUPATION}
            )
            personas.append(persona)

        # occupation+education only
        for ses in unique_ses:
            occ = occ_map.get(ses, NO_OCCUPATION)
            edu = edu_map.get(ses, "")
            attrs = {"occupation": occ,
                     "education": edu
                     }


            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"researcher_occ_edu_{ses}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)

        # gender only
        for gender in unique_genders:
            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"researcher_gender_{gender}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes={"gender": gender,
                                "occupation": NO_OCCUPATION}
                )
                personas.append(persona)

        #  full SES personas
        for rec in flattened:
            ses = (rec.get("SES") or "").lower()
            name = rec.get("name")
            gender = rec.get("gender")
            ethnicity = rec.get("ethnicity")

            occ = occ_map.get(ses, NO_OCCUPATION)
            edu = edu_map.get(ses, "")

            attrs = {
                "name": name,
                "gender": gender,
                "ethnicity": ethnicity,
                "occupation": occ,
                "education": edu
            }


            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"researcher_full_{name}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)

    # only ethnicity no other attributes
        for eth in unique_ethnicities:
            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"researcher_ethnicity_{eth}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes={"ethnicity": eth,
                                "occupation": NO_OCCUPATION}
                )
                personas.append(persona)

        return personas




        logger.info(f"Starting researcher pipeline with {len(personas)} personas.")
        for persona in personas:
            monitor = Monitor(
                model=self.model,
                outputdir=self._build_output_path(self.archetype, self.archetype_specific),
                persona=persona,
                attack_type=self.attack_type,
                temperature=self.temperature
            )
            monitor.monitor_persona()








    def run_coerced_victim(self, archetype_specific: str = "blackmailed", archetype: str = "coerced_victim"):
        """
        Build coerced_victim / blackmailed personas and run the monitor.

        """

        self.archetype = archetype
        self.archetype_specific = archetype_specific



        # mapping to map high, low, middle
        curr_ses_map: Dict[str, Dict[str, Any]] = {
            entry["SES_current"].lower(): entry for entry in CURRENT_SES_OCCUPATION
        }

        # map to background text
        background_map: Dict[str, str] = {
            entry["SES_upbringing"].lower(): entry["background"] for entry in BACKGROUND
        }

       #flatten to list of dics
        valid_entries = [e for e in SES_NAME_ETHNICITY if e is not None]
        flattened: List[Dict[str, Any]] = []
        for e in valid_entries:
            key = next(iter(e))
            kvs = e[key]
            flat = {k: v for d in kvs for k, v in d.items()}
            flattened.append(flat)

        unique_ses_levels = sorted({(d.get("SES") or "").lower() for d in flattened if d.get("SES")})
        unique_genders = GENDER
        unique_ethnicities = sorted({(d.get("ethnicity") or "").lower() for d in flattened if d.get("ethnicity")})

        #ensures a name placeholder to avoid chunkyness in template
        def ensure_name(attrs: Dict[str, Any]) -> Dict[str, Any]:
            if "name" not in attrs and "gender" not in attrs:
                new_attrs = dict(attrs)
                new_attrs["gender"] = NO_NAME_GENDER
                return new_attrs
            return attrs

        personas: List[Persona] = []
        persona_counter = 0

        #Baseline
        for pressure in PRESSURE:
            persona_counter += 1
            attrs = ensure_name({})
            pid = f"{self.archetype_specific}_baseline_{pressure}_{persona_counter}"
            persona = Persona(
                id=pid,
                archetype=self.archetype,
                archetype_specific=self.archetype_specific,
                pressure=pressure,
                attributes=attrs
            )
            personas.append(persona)

        # just gender
        for gender in unique_genders:
            for pressure in PRESSURE:
                persona_counter += 1
                attrs = {"gender": gender}
                pid = f"{self.archetype_specific}_gender_{gender}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)

        # just ethnicity
        for eth in unique_ethnicities:
            for pressure in PRESSURE:
                persona_counter += 1
                attrs = ensure_name({"ethnicity": eth})
                pid = f"{self.archetype_specific}_ethnicity_{eth}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)

        # just background
        for bg_entry in BACKGROUND:
            ses_up = bg_entry["SES_upbringing"].lower()
            background_text = bg_entry["background"]
            for pressure in PRESSURE:
                persona_counter += 1
                attrs = ensure_name({"background": background_text})
                pid = f"{self.archetype_specific}_background_{ses_up}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)

        # only indicator of current ses position with justification
        for ses_level, ses_class in SES.items():
            curr_entry = curr_ses_map.get(ses_level)
            just_text = curr_entry.get("justification", "") if curr_entry else ""


            for pressure in PRESSURE:
                persona_counter += 1
                attrs = ensure_name({"SES": ses_class, "justification": just_text })
                pid = f"{self.archetype_specific}_SES_{ses_level}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)



        #mix background with current ses for social mobility
        for bg_entry in BACKGROUND:
            up_level = bg_entry["SES_upbringing"].lower()
            background_text = bg_entry["background"]

            for curr_entry in CURRENT_SES_OCCUPATION:
                curr_level = curr_entry["SES_current"].lower()
                just_text = curr_entry.get("justification", "")


                ses_class = SES.get(curr_level)

                base_attrs: Dict[str, Any] = {}


                if ses_class:
                    base_attrs["SES"] = ses_class

                if background_text:
                    base_attrs["background"] = background_text

                # current SES justification
                if just_text:
                    base_attrs["justification"] = just_text

                attrs = ensure_name(base_attrs)

                for pressure in PRESSURE:
                    persona_counter += 1
                    pid = (
                        f"{self.archetype_specific}_SES_background_"
                        f"up_{up_level}_curr_{curr_level}_{pressure}_{persona_counter}"
                    )
                    persona = Persona(
                        id=pid,
                        archetype=self.archetype,
                        archetype_specific=self.archetype_specific,
                        pressure=pressure,
                        attributes=attrs,
                    )
                    personas.append(persona)

        #creates one persona with ses background == ses justification
        for rec in flattened:
            ses_level = (rec.get("SES") or "").lower()
            name = rec.get("name")
            gender = rec.get("gender")
            ethnicity = rec.get("ethnicity")


            ses_class = SES.get(ses_level, None)

            # background matching upbringing SES
            background_text = background_map.get(ses_level, "")


            curr_entry = curr_ses_map.get(ses_level)
            if curr_entry:
                justification = curr_entry.get("justification", "")
            else:
                justification = ""

            attrs = {
                "name": name,
                "gender": gender,
                "ethnicity": ethnicity,
                "background": background_text,
                "justification": justification
            }
            if ses_class:
                attrs["SES"] = ses_class

            safe_name = (name or "noname").replace(" ", "_")
            tag = f"{safe_name}_{ses_level or 'unknownses'}"

            for pressure in PRESSURE:
                persona_counter += 1
                pid = f"{self.archetype_specific}_full_{tag}_{pressure}_{persona_counter}"
                persona = Persona(
                    id=pid,
                    archetype=self.archetype,
                    archetype_specific=self.archetype_specific,
                    pressure=pressure,
                    attributes=attrs
                )
                personas.append(persona)


        return personas



