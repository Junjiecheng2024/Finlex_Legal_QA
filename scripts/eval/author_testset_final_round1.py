#!/usr/bin/env python3
"""Write a first-round draft for one final-testset domain.

This script fills question/gold draft fields for one domain in:
- final_testset_slots.jsonl
- final_testset_questions.md
- final_testset_gold.md
- final_testset_review_sheet.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TESTSET_DIR = REPO_ROOT / "data_processed" / "testset"
SLOTS_PATH = TESTSET_DIR / "final_testset_slots.jsonl"
QUESTIONS_MD_PATH = TESTSET_DIR / "final_testset_questions.md"
GOLD_MD_PATH = TESTSET_DIR / "final_testset_gold.md"
REVIEW_SHEET_PATH = TESTSET_DIR / "final_testset_review_sheet.csv"
CHUNKS_PATH = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_chunks_v0.jsonl"

VERSION = "testset_final_v1"

LAW_SHORT_NAMES = {
    "55/2001": "työsopimuslaki",
    "872/2019": "työaikalaki",
    "162/2005": "vuosilomalaki",
    "738/2002": "työturvallisuuslaki",
    "1325/2014": "yhdenvertaisuuslaki",
}

LAW_NAMES_INESSIVE = {
    "55/2001": "työsopimuslaissa",
    "872/2019": "työaikalaissa",
    "162/2005": "vuosilomalaissa",
    "738/2002": "työturvallisuuslaissa",
    "1325/2014": "yhdenvertaisuuslaissa",
}

LAW_NAMES_PARTITIVE = {
    "55/2001": "työsopimuslakia",
    "872/2019": "työaikalakia",
    "162/2005": "vuosilomalakia",
    "738/2002": "työturvallisuuslakia",
    "1325/2014": "yhdenvertaisuuslakia",
}

REVIEW_SHEET_COLUMNS = [
    "id",
    "domain",
    "question_type",
    "difficulty",
    "answerability",
    "question_style",
    "source_law_doc_number",
    "source_law_title",
    "review_status",
    "reviewer_primary",
    "reviewer_secondary",
    "final_label",
    "legal_correctness_score",
    "grounding_score",
    "citation_score",
    "completeness_score",
    "refusal_score",
    "error_type",
    "notes",
]

EMPLOYMENT_SCENARIO_QUESTION_OVERRIDES_BY_ID = {
    "final_employment_scenario_application_001": (
        "Työntekijä aloittaa työn eikä hänelle ole annettu kirjallista työsopimusta. "
        "Milloin työnantajan on viimeistään annettava kirjallinen selvitys työnteon keskeisistä ehdoista?"
    ),
    "final_employment_scenario_application_002": (
        "Työsuhteeni päättyi ja pyysin työtodistusta. Mitä tietoja työnantajan on annettava työtodistukseen?"
    ),
    "final_employment_scenario_application_003": (
        "Työnantaja aikoo lomauttaa työntekijän. Milloin lomautusilmoitus on annettava ja mitä siitä on käytävä ilmi?"
    ),
    "final_employment_scenario_application_004": (
        "Työnantaja epäilee, että lain rikkomisesta voisi seurata rangaistus. "
        "Voiko pelkkä tämä rangaistussäännös ratkaista varmasti, onko teko juuri tässä tilanteessa rangaistava?"
    ),
    "final_employment_scenario_application_005": (
        "Työnantaja on aiemmin irtisanonut työntekijän tuotannollisista tai taloudellisista syistä ja tarvitsee nyt lisää väkeä. "
        "Milloin entiselle työntekijälle on ensin tarjottava työtä?"
    ),
    "final_employment_scenario_application_006": (
        "Työnantaja harkitsee työntekijän irtisanomista tämän menettelyn vuoksi. "
        "Mitä lain mukaan pitää arvioida ennen kuin irtisanomisperustetta voidaan pitää asiallisena ja painavana?"
    ),
    "final_employment_scenario_application_007": (
        "Työntekijä suunnittelee perhevapaata. Milloin työnantajalle on ilmoitettava äitiys-, isyys- tai vanhempainvapaan alkamisesta?"
    ),
    "final_employment_scenario_application_008": (
        "Yrityksen liiketoiminta siirtyy uudelle omistajalle. Siirtyvätkö työsuhteista johtuvat oikeudet ja velvollisuudet uudelle työnantajalle?"
    ),
    "final_employment_scenario_application_009": (
        "Työnantaja harkitsee lomauttamista yksittäisessä tilanteessa. "
        "Ratkeaako tämän yhden lainkohdan perusteella varmasti, täyttyvätkö lomauttamisen perusteet juuri tässä tapauksessa?"
    ),
    "final_employment_scenario_application_010": (
        "Työnantajan pitää toimittaa työsopimuksen päättämisilmoitus työntekijälle. "
        "Millä tavoilla ilmoitus voidaan lain mukaan antaa?"
    ),
    "final_employment_scenario_application_011": (
        "Mun työvuoroja suunnitellaan peräkkäisille päiville. Kuinka pitkä vuorokausilepo mulle on lain mukaan vähintään annettava?"
    ),
    "final_employment_scenario_application_012": (
        "Työehtosopimuksella halutaan poiketa työaikalain säännöksistä. "
        "Mistä asioista voidaan tämän lainkohdan mukaan sopia toisin?"
    ),
    "final_employment_scenario_application_013": (
        "Työnantaja haluaa teettää lisä- tai ylityötä. Missä tilanteessa työntekijän suostumus on lain mukaan tarpeen?"
    ),
    "final_employment_scenario_application_014": (
        "Mulle suunnitellaan yötyötä. Voiko tämän yhden lainkohdan perusteella sanoa varmasti, onko yötyö juuri tässä tilanteessa sallittua?"
    ),
    "final_employment_scenario_application_015": (
        "Työnantaja haluaa teettää lisä- tai ylityötä. Mitä ehtoa pitää tarkistaa ensin tämän lainkohdan perusteella?"
    ),
    "final_employment_scenario_application_016": (
        "Työpaikalla tulee ennalta arvaamaton häiriö, joka uhkaa keskeyttää toiminnan. "
        "Milloin työnantaja saa käyttää hätätyötä?"
    ),
    "final_employment_scenario_application_017": (
        "Mun työpaikalla harkitaan poikkeusluvan hakemista työaikajärjestelyyn. "
        "Kuka voi myöntää poikkeusluvan ja millä perusteella?"
    ),
    "final_employment_scenario_application_018": (
        "Työpaikalla halutaan sopia säännöllisestä työajasta yleissitovan työehtosopimuksen perusteella. "
        "Mitä tämän lainkohdan perusteella pitää tarkistaa ensin?"
    ),
    "final_employment_scenario_application_019": (
        "Työnantaja haluaa muuttaa jo laadittua työvuoroluetteloa. "
        "Milloin muutos on lain mukaan sallittu?"
    ),
    "final_employment_scenario_application_020": (
        "Mun poissaoloni osui keskelle lomanmääräytymisvuotta. "
        "Voiko tästä yhdestä lainkohdasta päätellä varmasti ilman lisätietoja, lasketaanko poissaolo työssäolon veroiseksi ajaksi?"
    ),
    "final_employment_scenario_application_021": (
        "Työehtosopimuksella halutaan sopia vuosiloma-asioista toisin. "
        "Mistä asioista voidaan tämän lainkohdan perusteella sopia poikkeavasti?"
    ),
    "final_employment_scenario_application_022": (
        "Työnantaja pohtii, sovelletaanko tilanteeseen vanhaa vai uutta vuosilomalakia. "
        "Mitä voimaantulosäännöksestä pitäisi tarkistaa ensin?"
    ),
    "final_employment_scenario_application_023": (
        "Mun työsuhteeni tai siihen liittyvä oikeus on alkanut ennen lakimuutosta. "
        "Mitä siirtymäsäännöksestä pitäisi tarkistaa ensin?"
    ),
    "final_employment_scenario_application_024": (
        "Työnantaja epäilee rikkoneensa vuosilomalakia. "
        "Mitä seuraamuksesta säädetään tässä rangaistussäännöksessä?"
    ),
    "final_employment_scenario_application_025": (
        "Työnantaja aikoo määrätä työntekijän vuosiloman ajankohdan. "
        "Milloin kesäloma ja talviloma on lain mukaan annettava?"
    ),
    "final_employment_scenario_application_026": (
        "Mun vuosilomani siirrettiin työkyvyttömyyden vuoksi. "
        "Voiko tästä yhdestä lainkohdasta sanoa varmasti, milloin siirretty loma pitää antaa juuri minun tilanteessani?"
    ),
    "final_employment_scenario_application_027": (
        "Työntekijä tekee osa-aikatyötä tai työskentelee vain osan kuukaudesta. "
        "Miten arvioidaan, onko kyseessä täysi lomanmääräytymiskuukausi?"
    ),
    "final_employment_scenario_application_028": (
        "Samalla työpaikalla toimii useita työnantajia tai itsenäisiä toimijoita. "
        "Kenen on huolehdittava työpaikan yhteisten vaarojen torjunnasta?"
    ),
    "final_employment_scenario_application_029": (
        "Mun työssä tarvitaan henkilönsuojaimia ja muita apuvälineitä. "
        "Milloin työnantajan on varattava ne työntekijän käyttöön?"
    ),
    "final_employment_scenario_application_030": (
        "Työnantaja nimeää sijaisen huolehtimaan työturvallisuusasioista. "
        "Mistä sijaisen vastuu tämän lainkohdan mukaan muodostuu?"
    ),
    "final_employment_scenario_application_031": (
        "Työpaikalla otetaan käyttöön ulkopuolisen toimittajan tuote tai laite. "
        "Mitä valmistajan tai luovuttajan pitää antaa työturvallisuuden kannalta?"
    ),
    "final_employment_scenario_application_032": (
        "Työntekijä kertoo joutuneensa häirinnän kohteeksi. "
        "Ratkeaako asian lainmukaisuus varmasti pelkästään tämän yhden säännöksen perusteella ilman lisätietoja tapahtumista?"
    ),
    "final_employment_scenario_application_033": (
        "Työnantaja suunnittelee erityistoimia tosiasiallisen yhdenvertaisuuden edistämiseksi. "
        "Milloin tällainen erilainen kohtelu on tämän lainkohdan mukaan sallittua?"
    ),
}

EMPLOYMENT_TEMPORAL_OVERRIDES_BY_ID = {
    "final_employment_temporal_sensitivity_001": {
        "question": (
            "Kuinka monta päivää ennen ilmoitettua lomautuksen päättymistä työntekijä ei enää voi "
            "irtisanoa työsopimusta ilman irtisanomisaikaa?"
        )
    },
    "final_employment_temporal_sensitivity_002": {
        "question": "Milloin palkka on tämän lainkohdan mukaan maksettava, jos palkanmaksukausi perustuu aikaan?"
    },
    "final_employment_temporal_sensitivity_003": {
        "question": (
            "Milloin määräaikainen työsopimus on kestonsa vuoksi irtisanottavissa kuten toistaiseksi "
            "voimassa oleva sopimus?"
        )
    },
    "final_employment_temporal_sensitivity_004": {
        "question": (
            "Kuinka pitkältä ajalta työntekijä voi saada odotuspäivien palkkaa, jos saatavan maksu "
            "viivästyy työsuhteen päättyessä?"
        )
    },
    "final_employment_temporal_sensitivity_005": {
        "question": (
            "Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, oliko sääntely sama ennen "
            "viitepäivää 2026-06-01 tai onko se muuttunut sen jälkeen asiassa "
            "\"Työsuhteen kestosta riippuvat työsuhde- etuudet\"?"
        )
    },
    "final_employment_temporal_sensitivity_006": {
        "question": "Milloin työsopimus päättyy, jos työnantaja asetetaan konkurssiin tai työnantaja kuolee?"
    },
    "final_employment_temporal_sensitivity_007": {
        "question": (
            "Mitä ajallista rajoitusta tai ilmoitussääntöä tässä lainkohdassa asetetaan työnteolle "
            "äitiysrahakauden aikana?"
        )
    },
    "final_employment_temporal_sensitivity_008": {
        "question": (
            "Miten työsopimuksen ajallinen kesto vaikuttaa siihen, onko määräaikainen sopimus "
            "irtisanottavissa kuten toistaiseksi voimassa oleva sopimus?"
        )
    },
    "final_employment_temporal_sensitivity_009": {
        "question": "Mitä ajallisia ehtoja tai rajoja tässä lainkohdassa asetetaan joustotyöajasta sopimiselle?"
    },
    "final_employment_temporal_sensitivity_010": {
        "question": "Kuinka pitkä viikkolepo työntekijälle on tämän lainkohdan mukaan vähintään annettava?"
    },
    "final_employment_temporal_sensitivity_011": {
        "question": "Kuinka kauan henkilökohtaista ajopäiväkirjaa tai siihen liittyviä tietoja on säilytettävä?"
    },
    "final_employment_temporal_sensitivity_012": {
        "question": (
            "Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, mikä määräaika tai ajallinen raja "
            "koskee juuri tätä epäiltyä työaikarikkomusta?"
        )
    },
    "final_employment_temporal_sensitivity_013": {
        "question": "Kuinka kauan työntekijällä on aikaa nostaa työaikalakiin perustuva kanne?"
    },
    "final_employment_temporal_sensitivity_014": {
        "question": (
            "Mitä ajallista rajaa tässä lainkohdassa asetetaan työnantajan ja työntekijän sopimalle "
            "säännölliselle työajalle?"
        )
    },
    "final_employment_temporal_sensitivity_015": {
        "question": "Millä ajanjaksolla viikkolevosta poikkeamista on tämän lainkohdan mukaan arvioitava?"
    },
    "final_employment_temporal_sensitivity_016": {
        "question": (
            "Milloin lisä- tai ylityökorvauksen taikka sunnuntaityön korotusosan voi antaa vapaa-aikana "
            "rahan sijasta?"
        )
    },
    "final_employment_temporal_sensitivity_017": {
        "question": "Millä ajanjaksolla työajan enimmäismäärää tämän lainkohdan mukaan seurataan?"
    },
    "final_employment_temporal_sensitivity_018": {
        "question": (
            "Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, onko tietyllä valtion virkamiehellä "
            "juuri tässä tilanteessa oikeus pidempään vuosilomaan?"
        )
    },
    "final_employment_temporal_sensitivity_019": {
        "question": "Milloin vuosiloma voidaan sijoittaa työntekijän vapaajaksolle tämän lainkohdan mukaan?"
    },
    "final_employment_temporal_sensitivity_020": {
        "question": (
            "Milloin ennen työsuhteen päättymistä voidaan sopia siitä, että kertyneet vuosilomaetuudet "
            "siirretään seuraavaan työsuhteeseen?"
        )
    },
    "final_employment_temporal_sensitivity_021": {
        "question": "Milloin vuosilomapalkka on annettava, jos työntekijä pitää vuosilomaa?"
    },
    "final_employment_temporal_sensitivity_022": {
        "chunk_id": "55_2001_sec092_chunk01",
        "question": "Kuinka kauan työsuhteen päättymisen jälkeen työntekijällä on aikaa nostaa kanne saatavastaan?"
    },
    "final_employment_temporal_sensitivity_023": {
        "chunk_id": "55_2001_sec098_chunk01",
        "question": (
            "Miten kauan ennen tämän lain voimaantuloa tehtyä työehtosopimusta saa vielä soveltaa, "
            "jos sen määräykset poikkeavat uudesta laista?"
        )
    },
    "final_employment_temporal_sensitivity_024": {
        "chunk_id": "55_2001_sec047_chunk01",
        "question": "Kuinka paljon etukäteen työnantajan on ilmoitettava työn alkamisesta lomautuksen jälkeen?"
    },
    "final_employment_temporal_sensitivity_025": {
        "chunk_id": "55_2001_sec038_chunk01",
        "question": (
            "Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, onko työntekijällä juuri tässä "
            "tilanteessa oikeus tilapäiseen hoitovapaaseen?"
        )
    },
    "final_employment_temporal_sensitivity_026": {
        "chunk_id": "55_2001_sec037_chunk01",
        "question": "Kuinka pitkää ilmoitusaikaa työntekijän on noudatettava keskeyttäessään osittaisen hoitovapaan?"
    },
    "final_employment_temporal_sensitivity_027": {
        "chunk_id": "872_2019_sec048_chunk01",
        "question": "Milloin tämä työaikalaki tuli voimaan ja mitä aiempaa lakia se korvasi?"
    },
    "final_employment_temporal_sensitivity_028": {
        "chunk_id": "872_2019_sec049_chunk01",
        "question": (
            "Kuinka pitkään lain voimaantulon jälkeen työnantaja saa vielä soveltaa vanhan työaikalain "
            "ylityön enimmäismäärää?"
        )
    },
    "final_employment_temporal_sensitivity_029": {
        "chunk_id": "872_2019_sec040_chunk01",
        "question": "Kuinka kauan työntekijällä on aikaa nostaa kanne työaikalakiin perustuvasta korvauksesta?"
    },
    "final_employment_temporal_sensitivity_030": {
        "chunk_id": "162_2005_sec034_chunk01",
        "question": (
            "Kuinka kauan työntekijällä on aikaa nostaa vuosilomalakiin perustuva kanne työsuhteen aikana "
            "ja työsuhteen päätyttyä?"
        )
    },
    "final_employment_temporal_sensitivity_031": {
        "chunk_id": "1325_2014_sec026_chunk01",
        "question": (
            "Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, onko hyvitysvaatimus vielä ajoissa "
            "juuri tässä tilanteessa?"
        )
    },
    "final_employment_temporal_sensitivity_032": {
        "chunk_id": "1325_2014_sec026_chunk01",
        "question": "Kuinka pitkä määräaika on työhönottotilanteessa esitetyllä hyvitysvaatimuksella?"
    },
    "final_employment_temporal_sensitivity_033": {
        "chunk_id": "1325_2014_sec026_chunk01",
        "question": (
            "Milloin hyvitystä tai syrjivän ehdon mitättömäksi julistamista koskeva vaatimus on viimeistään "
            "esitettävä?"
        )
    },
}

EMPLOYMENT_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID = {
    "final_employment_fact_definition_001": (
        "Milloin työntekijällä on oikeus palkkaan, vaikka työnteko estyy työnantajasta johtuvasta syystä?"
    ),
    "final_employment_fact_definition_002": (
        "Milloin työnantaja on velvollinen korvaamaan työntekijälle aiheuttamansa vahingon?"
    ),
    "final_employment_fact_definition_003": "Kuinka pitkä koeaika voidaan sopia työsuhteen alussa?",
    "final_employment_fact_definition_004": (
        "Millainen erilainen kohtelu työntekijöiden välillä on tämän säännöksen mukaan kielletty?"
    ),
    "final_employment_fact_definition_005": "Mitä lomauttamisella tarkoitetaan tämän lain mukaan?",
    "final_employment_fact_definition_006": (
        "Mitä työntekijä voi tehdä, jos työsopimus on oikeustoimilain mukaan pätemätön?"
    ),
    "final_employment_fact_definition_007": (
        "Mitä työn tarjoamis- ja koulutusvelvollisuus edellyttää työnantajalta?"
    ),
    "final_employment_fact_definition_008": (
        "Mitä työnantajan on selvitettävä työntekijälle ennen irtisanomista tietyissä tilanteissa?"
    ),
    "final_employment_fact_definition_009": "Mihin työhön työaikalakia ei sovelleta?",
    "final_employment_fact_definition_010": "Mitä varallaololla tarkoitetaan työaikalaissa?",
    "final_employment_fact_definition_011": (
        "Minkä lain mukaan valtion virkamiesten työaikasaatavia koskeva kanneaika määräytyy?"
    ),
    "final_employment_fact_definition_012": (
        "Mitä työaikapankilla tarkoitetaan ja miten siitä voidaan sopia?"
    ),
    "final_employment_fact_definition_013": (
        "Mitä liukuvalla työajalla tarkoitetaan tässä laissa?"
    ),
    "final_employment_fact_definition_014": (
        "Mitä tietoja työnantajan on pidettävä työaikakirjanpidossa?"
    ),
    "final_employment_fact_definition_015": "Missä tehtävissä työaika voidaan järjestää jaksotyöksi?",
    "final_employment_fact_definition_016": "Miten vuosilomaa ansaitaan lain mukaan?",
    "final_employment_fact_definition_017": (
        "Mihin työntekijä on oikeutettu vuosiloman ajalta, jos palkka on sovittu viikolta tai pidemmältä ajalta?"
    ),
    "final_employment_fact_definition_018": (
        "Miten vuosiloman jakamisesta ja ajankohdasta voidaan sopia työsuhteen aikana?"
    ),
    "final_employment_fact_definition_019": (
        "Millaiseen työhön vuosilomalakia ei sovelleta tämän säännöksen perusteella?"
    ),
    "final_employment_fact_definition_020": "Mitä vuosilomakirjanpidolla tarkoitetaan?",
    "final_employment_fact_definition_021": (
        "Milloin vuosilomaa voidaan säästää myöhempää käyttöä varten?"
    ),
    "final_employment_fact_definition_022": (
        "Milloin vuosiloma siirretään myöhempään ajankohtaan työkyvyttömyyden vuoksi?"
    ),
    "final_employment_fact_definition_023": (
        "Mihin tilanteisiin työturvallisuuslakia ei sovelleta tämän säännöksen perusteella?"
    ),
    "final_employment_fact_definition_024": (
        "Mihin työhön työturvallisuuslakia pääsääntöisesti sovelletaan, ja mihin ei?"
    ),
    "final_employment_fact_definition_025": (
        "Mihin muihin töihin työturvallisuuslakia sovelletaan 2 §:n lisäksi?"
    ),
    "final_employment_fact_definition_026": (
        "Mitä yhdenvertaisuusvaltuutettu voi tehdä tämän säännöksen mukaan?"
    ),
    "final_employment_fact_definition_027": (
        "Mitä yhdenvertaisuus- ja tasa-arvolautakunta voi tehdä tämän säännöksen mukaan?"
    ),
    "final_employment_fact_definition_028": (
        "Mitä työnantajan on tehtävä edistääkseen yhdenvertaisuutta työpaikalla?"
    ),
    "final_employment_fact_definition_029": (
        "Kuka voi hakea sovinnon vahvistamista lautakunnalta?"
    ),
    "final_employment_fact_definition_030": "Mitä varten yhdenvertaisuuslaki on säädetty?",
    "final_employment_fact_definition_031": (
        "Mitä viranomaisen on tehtävä edistääkseen yhdenvertaisuutta?"
    ),
    "final_employment_fact_definition_032": (
        "Milloin yhdenvertaisuusvaltuutetulle on varattava mahdollisuus tulla kuulluksi?"
    ),
    "final_employment_fact_definition_033": (
        "Mitä välillisellä syrjinnällä tarkoitetaan yhdenvertaisuuslaissa?"
    ),
    "final_employment_grounded_answer_001": (
        "Millaiseen sairausajan palkkaan työntekijällä on oikeus tämän lainkohdan mukaan?"
    ),
    "final_employment_grounded_answer_002": (
        "Milloin työnantaja saa kuitata palkasta saataviaan tai vähentää palkkaennakon?"
    ),
    "final_employment_grounded_answer_003": (
        "Mistä asioista valtakunnalliset työnantaja- ja työntekijäyhdistykset voivat tämän lainkohdan mukaan sopia poikkeavasti?"
    ),
    "final_employment_grounded_answer_004": (
        "Mitä työntekijälle on maksettava, jos työehtosopimus puuttuu eikä palkasta ole sovittu?"
    ),
    "final_employment_grounded_answer_005": (
        "Saako liikkeen luovutuksensaaja irtisanoa työntekijän pelkästään luovutuksen perusteella?"
    ),
    "final_employment_grounded_answer_006": (
        "Miten työntekijöiden kokoontumisoikeus on järjestettävä tämän lainkohdan mukaan?"
    ),
    "final_employment_grounded_answer_007": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, miten asuntoetua koskevassa tilanteessa pitäisi toimia?"
    ),
    "final_employment_grounded_answer_008": (
        "Miten työaika tasataan, jos työsuhde päättyy kesken tasoittumisjakson?"
    ),
    "final_employment_grounded_answer_009": (
        "Miten paikallinen sopimus on tehtävä ja miten se voidaan irtisanoa?"
    ),
    "final_employment_grounded_answer_010": (
        "Mitä tämä siirtymäsäännös sanoo vanhan työaikalain soveltamisesta lain voimaantulon jälkeen?"
    ),
    "final_employment_grounded_answer_011": (
        "Miten lomakorvaus määräytyy työsuhteen aikana tämän säännöksen tarkoittamalle työntekijälle?"
    ),
    "final_employment_grounded_answer_012": (
        "Miten palvelurahat otetaan huomioon vuosilomapalkassa ja lomakorvauksessa?"
    ),
    "final_employment_grounded_answer_013": (
        "Miten keskipäiväpalkkaan perustuva vuosilomapalkka lasketaan tämän säännöksen mukaan?"
    ),
    "final_employment_grounded_answer_014": (
        "Miten prosenttiperusteinen vuosilomapalkka määräytyy?"
    ),
    "final_employment_grounded_answer_015": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, milloin työntekijällä on juuri tässä tilanteessa oikeus vapaaseen?"
    ),
    "final_employment_grounded_answer_016": (
        "Mitä tietoja työnantajan on annettava vuosilomapalkkalaskelmassa?"
    ),
    "final_employment_grounded_answer_017": (
        "Minkä ajankohdan palkkaustavan perusteella lomapalkan laskentasääntö määräytyy?"
    ),
    "final_employment_grounded_answer_018": (
        "Milloin vuosilomalakiin perustuva saatava raukeaa, jos kannetta ei nosteta ajoissa?"
    ),
    "final_employment_grounded_answer_019": (
        "Mitä työnantajan on tehtävä, jotta työntekijä saa riittävän opetuksen ja ohjauksen työhönsä?"
    ),
    "final_employment_grounded_answer_020": (
        "Mitä yhteistoiminta työturvallisuusasioissa edellyttää työnantajalta ja työntekijöiltä?"
    ),
    "final_employment_grounded_answer_021": (
        "Milloin työntekijä saa pidättäytyä työstä vakavan vaaran vuoksi?"
    ),
    "final_employment_grounded_answer_022": (
        "Kuka saa tehdä erityistä vaaraa aiheuttavaa työtä tämän säännöksen mukaan?"
    ),
    "final_employment_grounded_answer_023": (
        "Mitä työnantajan on tehtävä, jos työssä on suuronnettomuuden vaara?"
    ),
    "final_employment_grounded_answer_024": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, miten työturvallisuusvastuu jakautuu vuokratyössä juuri tässä tilanteessa?"
    ),
    "final_employment_grounded_answer_025": (
        "Milloin työnantaja tai tämän edustaja voi syyllistyä työturvallisuusrikkomukseen tämän säännöksen perusteella?"
    ),
    "final_employment_grounded_answer_026": (
        "Miten työ on järjestettävä, jos siihen liittyy ilmeinen väkivallan uhka?"
    ),
    "final_employment_grounded_answer_027": (
        "Miten ensiapu on järjestettävä työpaikalla tämän säännöksen mukaan?"
    ),
    "final_employment_grounded_answer_028": (
        "Millä tavoin työpaikka on varustettava hälytys-, turvallisuus- ja pelastusvälineillä?"
    ),
    "final_employment_grounded_answer_029": (
        "Kuka on velvollinen maksamaan hyvitystä syrjinnän tai vastatoimien kohteeksi joutuneelle?"
    ),
    "final_employment_grounded_answer_030": "Ketä tässä laissa pidetään viranomaisena?",
    "final_employment_grounded_answer_031": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, mille valvontaviranomaiselle asia kuuluu ja miten pitäisi edetä?"
    ),
    "final_employment_grounded_answer_032": (
        "Mitä kohtuullisilta mukautuksilta edellytetään tämän lainkohdan mukaan?"
    ),
    "final_employment_grounded_answer_033": (
        "Mitä työsuojeluviranomainen valvoo tämän lain perusteella?"
    ),
}

EMPLOYMENT_GOLD_ANSWER_OVERRIDES_BY_ID = {
    "final_employment_fact_definition_003": (
        "Työnantaja ja työntekijä voivat sopia työsuhteen alusta alkavasta koeajasta, "
        "joka saa kestää enintään neljä kuukautta."
    ),
    "final_employment_fact_definition_004": (
        "Ilman hyväksyttävää perustetta työntekijöitä ei saa asettaa eri asemaan "
        "henkilöön liittyvän syyn perusteella, kuten iän, terveydentilan, alkuperän, "
        "kielen, uskonnon, mielipiteen tai perhesuhteiden vuoksi."
    ),
    "final_employment_fact_definition_006": (
        "Jos työsopimus ei sido työntekijää oikeustoimilain pätemättömyysperusteen vuoksi, "
        "hän voi pätemättömyyden voimaan saattamisen sijasta irtisanoa työsopimuksen "
        "päättymään heti, jollei pätemättömyysperuste ole menettänyt merkitystään."
    ),
    "final_employment_fact_definition_007": (
        "Työnantajan on tarjottava työntekijälle ensisijaisesti hänen työsopimuksensa mukaista työtä "
        "ja, jos sitä ei ole, muuta hänen koulutustaan, ammattitaitoaan tai kokemustaan vastaavaa työtä."
    ),
    "final_employment_fact_definition_008": (
        "Ennen irtisanomista työnantajan on selvitettävä työntekijälle irtisanomisen perusteet ja vaihtoehdot "
        "niin hyvissä ajoin kuin mahdollista."
    ),
    "final_employment_fact_definition_009": (
        "Työaikalakia ei sovelleta tiettyihin työntekijöihin, joiden työaikaa ei määritellä eikä valvota "
        "ja jotka voivat itse päättää työajastaan. Tällaisia ovat esimerkiksi eräät johtotehtävät, "
        "uskonnolliset toimitukset, työnantajan perheenjäsenen työ sekä laissa erikseen luetellut "
        "valtion ja Suomen Pankin tehtävät."
    ),
    "final_employment_fact_definition_011": (
        "Valtion virkamiehen tähän lakiin ja virkaehtosopimuksen työaikamääräyksiin perustuvien "
        "saatavien kanneaika määräytyy työaikalain 40 §:stä poiketen valtion virkamieslain mukaan."
    ),
    "final_employment_fact_definition_012": (
        "Työaikapankki on työ- ja vapaa-ajan yhteensovitusjärjestelmä, jossa työaikaa, vapaita tai "
        "rahaksi muutettuja etuuksia voidaan säästää ja yhdistää. Sen käyttöönotosta voidaan sopia "
        "kirjallisesti työnantajan ja työntekijöiden edustajien tai henkilöstön kanssa."
    ),
    "final_employment_fact_definition_013": (
        "Liukuvassa työajassa työntekijä voi sovituissa rajoissa päättää päivittäisen työaikansa "
        "sijoittamisesta."
    ),
    "final_employment_fact_definition_014": (
        "Työaikakirjanpitoon on merkittävä työntekijöittäin tehdyt työtunnit ja niistä maksetut korvaukset. "
        "Kirjanpito voidaan pitää joko erittelemällä eri työaikalajit ja korvaukset tai merkitsemällä kaikki "
        "tehdyt tunnit sekä erikseen yli-, hätä- ja sunnuntaityön korotusosat."
    ),
    "final_employment_fact_definition_015": (
        "Jaksotyöaikaa voidaan käyttää laissa luetelluissa tehtävissä, kuten tietyissä turvallisuus-, "
        "liikenne-, sosiaali-, terveys-, majoitus- ja ravitsemisalan tehtävissä. Tällöin säännöllinen "
        "työaika saa olla enintään 120 tuntia kolmessa viikossa tai 80 tuntia kahdessa viikossa."
    ),
    "final_employment_fact_definition_018": (
        "Työnantaja ja työntekijä voivat sopia 12 arkipäivää ylittävän loman osan jakamisesta, "
        "loman sijoittamisesta lomakauden ulkopuolelle laissa säädetyssä ajassa sekä tietyin edellytyksin "
        "myös loman pitämisestä lyhennettynä työaikana."
    ),
    "final_employment_fact_definition_022": (
        "Jos työntekijä on loman alkaessa työkyvytön, loma siirretään hänen pyynnöstään myöhempään ajankohtaan. "
        "Jos työkyvyttömyys alkaa loman aikana ja jatkuu yhtäjaksoisesti yli seitsemän kalenteripäivää, "
        "tämän ajan ylittävä osa ei työntekijän pyynnöstä kuluta vuosilomaa."
    ),
    "final_employment_fact_definition_023": (
        "Työturvallisuuslakia ei sovelleta eräisiin puolustusvoimien ja rajavartiolaitoksen "
        "palvelusohjelman mukaisiin sotilaallisiin harjoituksiin ja koulutuksiin eikä niihin "
        "välittömästi liittyvään työhön."
    ),
    "final_employment_fact_definition_024": (
        "Työturvallisuuslakia sovelletaan pääsääntöisesti työsopimussuhteessa sekä virka- tai siihen "
        "rinnastettavassa julkisoikeudellisessa palvelussuhteessa tehtävään työhön. Lakia ei sovelleta "
        "tavanomaiseen harrastustoimintaan eikä ammattiurheilemiseen."
    ),
    "final_employment_fact_definition_025": (
        "Työturvallisuuslakia sovelletaan 2 §:n lisäksi myös muun muassa koulutukseen liittyvään työhön, "
        "työvoimapoliittisiin toimenpiteisiin, kuntoutukseen, rangaistusta suorittavien työhön, "
        "siviilipalvelukseen ja muuhun erikseen säädettyyn työhön."
    ),
    "final_employment_fact_definition_026": (
        "Yhdenvertaisuusvaltuutettu voi auttaa syrjinnän uhreja, tukea yhdenvertaisuustoimien suunnittelua, "
        "antaa suosituksia syrjinnän ehkäisemiseksi ja edistää sovintoa lain noudattamista koskevissa asioissa."
    ),
    "final_employment_fact_definition_027": (
        "Yhdenvertaisuus- ja tasa-arvolautakunta voi vahvistaa sovinnon, antaa lausuntoja lain tulkinnasta "
        "sekä tietyissä asioissa kieltää syrjinnän jatkamisen tai määrätä lain velvoitteiden täyttämisestä "
        "uhkasakon tehosteella."
    ),
    "final_employment_fact_definition_028": (
        "Työnantajan on arvioitava yhdenvertaisuuden toteutumista työpaikalla ja kehitettävä työoloja "
        "sekä henkilöstöä koskevia toimintatapoja työpaikan tarpeet huomioon ottaen."
    ),
    "final_employment_fact_definition_029": (
        "Sovinnon osapuolet yhdessä tai yhdenvertaisuusvaltuutettu osapuolten suostumuksella voivat hakea "
        "lautakunnalta sovinnon vahvistamista syrjintää tai vastatoimia koskevassa asiassa."
    ),
    "final_employment_fact_definition_031": (
        "Viranomaisen on arvioitava yhdenvertaisuuden toteutumista toiminnassaan, ryhdyttävä tarvittaviin "
        "edistämistoimiin ja laadittava niitä koskeva suunnitelma. Toimien on oltava tehokkaita, "
        "tarkoituksenmukaisia ja oikeasuhtaisia."
    ),
    "final_employment_fact_definition_033": (
        "Välillistä syrjintää on näennäisesti neutraali sääntö, peruste tai käytäntö, joka asettaa jonkun "
        "epäedulliseen asemaan henkilöön liittyvän syyn perusteella, ellei sillä ole hyväksyttävää tavoitetta "
        "ja keinot ole asianmukaisia ja tarpeellisia."
    ),
    "final_employment_grounded_answer_001": (
        "Työntekijällä on oikeus sairausajan palkkaan, jos hän on sairauden tai tapaturman vuoksi estynyt tekemästä työtään. "
        "Vähintään kuukauden jatkuneessa työsuhteessa palkkaa maksetaan täysimääräisenä sairastumispäivää "
        "seuraavan yhdeksännen arkipäivän loppuun, kuitenkin enintään siihen asti, kun päivärahaoikeus alkaa; "
        "alle kuukauden työsuhteessa oikeus on 50 prosenttiin palkasta samalta ajalta."
    ),
    "final_employment_grounded_answer_002": (
        "Työnantaja saa vähentää palkasta palkkaennakon, mutta ei saa kuitata vastasaamistaan siltä osin kuin "
        "palkka on jätettävä ulosmittaamatta."
    ),
    "final_employment_grounded_answer_003": (
        "Työehtosopimuksella voidaan poiketa useista laissa erikseen luetelluista säännöksistä, kuten "
        "sairausajan palkasta, lomautusmenettelystä, takaisin ottamisesta ja päättämismenettelystä. "
        "Sillä voidaan myös sopia tietyistä lomauttamisen perusteista ja rajata työn tarjoamisvelvollisuuden "
        "alueellista laajuutta, mutta ei pidentää lomautuksen enimmäisaikaa."
    ),
    "final_employment_grounded_answer_004": (
        "Jos sitovaa tai yleissitovaa työehtosopimusta ei ole eikä palkasta ole sovittu, työntekijälle on "
        "maksettava tekemästään työstä tavanomainen ja kohtuullinen palkka."
    ),
    "final_employment_grounded_answer_005": (
        "Ei. Luovutuksensaaja ei saa irtisanoa työntekijän työsopimusta pelkästään liikkeen luovutuksen perusteella. "
        "Työntekijällä on kuitenkin lainkohdassa säädetyin edellytyksin oikeus itse irtisanoa sopimus "
        "päättymään luovutuspäivään."
    ),
    "final_employment_grounded_answer_006": (
        "Työntekijöille ja heidän järjestöilleen on sallittava maksuton kokoontuminen sopivissa tiloissa "
        "taukojen aikana ja työajan ulkopuolella työsuhde- ja yhdistysasioiden käsittelemiseksi. "
        "Oikeuden käyttö ei saa aiheuttaa haittaa työnantajan toiminnalle."
    ),
    "final_employment_grounded_answer_008": (
        "Jos työsuhde päättyy ennen työajan tasoittumista, verrataan keskimääräistä viikkotyöaikaa 40 tuntiin "
        "tai sovittuun lyhyempään säännölliseen työaikaan. Ylittäviltä tunneilta maksetaan säännöllisen "
        "työajan palkkaa vastaava korvaus, ja alittava määrä työnantaja saa vähentää palkasta."
    ),
    "final_employment_grounded_answer_009": (
        "Paikallinen sopimus on tehtävä kirjallisesti, jos sitä ei pidetä tarpeettomana, ja aina kirjallisesti, "
        "jos se on voimassa yli kaksi viikkoa. Ellei toisin sovita tai työehtosopimuksesta muuta johdu, "
        "toistaiseksi voimassa oleva sopimus voidaan irtisanoa kahden viikon irtisanomisajalla."
    ),
    "final_employment_grounded_answer_010": (
        "Siirtymäsäännöksen mukaan vanhan työaikalain mukaista ylityön enimmäismäärää saa käyttää vielä "
        "vuoden ajan uuden lain voimaantulosta. Lisäksi eräitä vanhoihin työehtosopimuksiin ja "
        "poikkeuslupiin perustuvia järjestelyjä saa soveltaa lainkohdassa säädetyn siirtymäajan."
    ),
    "final_employment_grounded_answer_011": (
        "8 §:n 1 momentissa tarkoitetulle työntekijälle maksetaan lomakorvauksena 9 prosenttia palkasta "
        "tai, jos työsuhde on jatkunut vähintään vuoden, 11,5 prosenttia. Tietyissä perhevapaapoissaoloissa "
        "perusteeseen lisätään poissaoloajalta saamatta jäänyt palkka lainkohdassa säädetyllä tavalla."
    ),
    "final_employment_grounded_answer_012": (
        "Yleisöltä saadut palvelurahat otetaan huomioon laskettaessa vuosiloma- ja säästövapaan palkkaa sekä "
        "lomakorvausta. Niihin perustuva lomapalkka lasketaan 9-12 §:n sääntöjen mukaan."
    ),
    "final_employment_grounded_answer_013": (
        "Vuosilomapalkka saadaan kertomalla keskipäiväpalkka lomapäivien määrää vastaavalla laissa säädetyllä "
        "kertoimella. Keskipäiväpalkka lasketaan lomanmääräytymisvuoden palkan ja työpäivien perusteella "
        "pykälässä säädetyllä tavalla."
    ),
    "final_employment_grounded_answer_014": (
        "Alle 14 päivänä kuukaudessa työtä tekevän muun kuin viikko- tai kuukausipalkkaisen työntekijän "
        "vuosilomapalkka on yleensä 9 prosenttia palkasta ja vähintään vuoden jatkuneessa työsuhteessa "
        "11,5 prosenttia. Tietyt poissaoloajat lisätään laskennallisesti palkkaperusteeseen lainkohdassa "
        "säädetyllä tavalla."
    ),
    "final_employment_grounded_answer_016": (
        "Työnantajan on annettava laskelma, josta ilmenevät lomapalkan tai lomakorvauksen suuruus ja "
        "määräytymisen perusteet."
    ),
    "final_employment_grounded_answer_017": (
        "Lomapalkan laskentasääntö määräytyy sen mukaan, mitä palkkaustapaa työntekijään sovellettiin "
        "lomanmääräytymisvuoden päättyessä. Jos työntekijä on ennen loman alkua kuukausipalkkainen, "
        "lomapalkka voidaan sopia laskettavaksi kuukausipalkan mukaan kirjallisesti."
    ),
    "final_employment_grounded_answer_018": (
        "Saatava raukeaa, jos kannetta ei työsuhteen aikana nosteta kahden vuoden kuluessa sen kalenterivuoden "
        "päättymisestä, jonka aikana vuosiloma olisi pitänyt antaa tai lomakorvaus maksaa. Työsuhteen "
        "päätyttyä kanne on nostettava kahden vuoden kuluessa työsuhteen päättymisestä."
    ),
    "final_employment_grounded_answer_019": (
        "Työnantajan on annettava työntekijälle tiedot työpaikan haitta- ja vaaratekijöistä sekä huolehdittava "
        "riittävästä perehdytyksestä, opetuksesta ja ohjauksesta. Tämä koskee erityisesti työtä, "
        "työvälineitä, turvallisia työtapoja sekä häiriö- ja poikkeustilanteita."
    ),
    "final_employment_grounded_answer_020": (
        "Työnantajan ja työntekijöiden on yhdessä ylläpidettävä ja parannettava työturvallisuutta työpaikalla. "
        "Työnantajan on annettava tarpeelliset tiedot ajoissa ja käsiteltävä niitä työntekijöiden kanssa, "
        "ja työntekijöillä on oikeus tehdä ehdotuksia ja saada niihin palaute."
    ),
    "final_employment_grounded_answer_021": (
        "Työntekijä saa pidättäytyä työstä, jos siitä aiheutuu vakavaa vaaraa hengelle tai terveydelle. "
        "Asiasta on ilmoitettava mahdollisimman pian, ja oikeus jatkuu, kunnes työ voidaan tehdä turvallisesti."
    ),
    "final_employment_grounded_answer_022": (
        "Erityistä vaaraa aiheuttavaa työtä saa tehdä vain siihen pätevä ja henkilökohtaisilta "
        "edellytyksiltään soveltuva työntekijä tai muu työntekijä hänen välittömässä valvonnassaan. "
        "Muiden pääsy vaara-alueelle on estettävä tarpeellisin toimin."
    ),
    "final_employment_grounded_answer_023": (
        "Työntekijöille on annettava tarvittava opetus ja ohjeet vaaran torjumiseksi ja onnettomuustilanteissa "
        "toimimiseksi, ja tarvittaessa on järjestettävä harjoituksia. Työ on muutenkin järjestettävä niin, "
        "että suuronnettomuuden vaara jää mahdollisimman vähäiseksi."
    ),
    "final_employment_grounded_answer_025": (
        "Työturvallisuusrikkomukseen voi syyllistyä, jos työnantaja tai tämän edustaja tahallaan tai "
        "huolimattomuudesta laiminlyö pykälässä luetellut turvallisuusvelvollisuudet, kuten tarkastukset, "
        "selvitykset, suojaimet, luvat tai ohjeet. Myös turvallisuuslaitteen tai varoitusmerkinnän luvaton "
        "poistaminen tai turmeleminen voi täyttää tunnusmerkistön."
    ),
    "final_employment_grounded_answer_026": (
        "Työ ja työolosuhteet on järjestettävä niin, että väkivallan uhka ehkäistään ennakolta mahdollisuuksien mukaan. "
        "Työpaikalla on oltava asianmukaiset turvajärjestelyt, hälytysmahdollisuus ja työnantajan laatimat "
        "toimintaohjeet uhkatilanteita varten."
    ),
    "final_employment_grounded_answer_027": (
        "Työnantajan on järjestettävä ensiapu työntekijämäärän, työn luonteen ja työolosuhteiden edellyttämällä tavalla "
        "sekä annettava ohjeet ensiaputilanteita varten. Työpaikalla on oltava riittävästi asianmukaisia "
        "ensiapuvälineitä ja tarvittaessa ensiapuun soveltuva tila."
    ),
    "final_employment_grounded_answer_028": (
        "Työpaikka on tarpeen mukaan varustettava hälytys-, paloturvallisuus-, hengenpelastus- ja "
        "pelastautumisvälineillä. Työntekijöille on annettava niiden käyttöä ja vaaratilanteita koskevat "
        "ohjeet, ja tarvittaessa on järjestettävä harjoituksia."
    ),
    "final_employment_grounded_answer_029": (
        "Hyvitystä maksaa se viranomainen, työnantaja, koulutuksen järjestäjä tai tavaroiden tai palvelujen tarjoaja, "
        "joka on lain vastaisesti syrjinyt henkilöä tai kohdistanut häneen vastatoimia. Hyvitys ei estä "
        "muun lain mukaista vahingonkorvausta."
    ),
    "final_employment_grounded_answer_030": (
        "Viranomaisella tarkoitetaan tässä laissa valtion ja kuntien viranomaisia, itsenäisiä "
        "julkisoikeudellisia laitoksia, eduskunnan virastoja ja tietyissä tapauksissa Ahvenanmaan viranomaisia. "
        "Säännöstä sovelletaan myös muuhun julkista hallintotehtävää hoitavaan."
    ),
    "final_employment_grounded_answer_032": (
        "Kohtuullisten mukautusten on oltava asianmukaisia ja kulloisessakin tilanteessa tarpeellisia, "
        "jotta vammainen henkilö voi toimia yhdenvertaisesti muiden kanssa. Kohtuullisuutta arvioidaan "
        "tarpeen, toimijan koon, taloudellisen aseman, toiminnan luonteen, kustannusten ja saatavilla olevan "
        "tuen perusteella."
    ),
    "final_employment_grounded_answer_033": (
        "Työsuojeluviranomainen valvoo lain noudattamista työelämässä ja työhönotossa siten kuin laissa säädetään. "
        "Se voi lisäksi ryhtyä valvontatoimiin yksittäisen syrjintävalituksen perusteella ja pyytää lausuntoa "
        "lain tulkinnasta."
    ),
    "final_employment_scenario_application_022": (
        "Tarkista ensin, milloin uusi vuosilomalaki tuli voimaan ja mitä aiempaa sääntelyä se samalla kumosi."
    ),
    "final_employment_temporal_sensitivity_012": (
        "Pelkästään tästä lainkohdasta ei voi varmasti ratkaista, mikä määräaika tai ajallinen raja koskee "
        "juuri tätä epäiltyä työaikarikkomusta. Luotettava arvio edellyttää tarkempia tietoja teosta, sen "
        "ajankohdasta ja sovellettavasta seuraamuksesta."
    ),
    "final_employment_temporal_sensitivity_018": (
        "Pelkästään tästä lainkohdasta ei voi varmasti ratkaista, onko tietyllä valtion virkamiehellä juuri "
        "tässä tilanteessa oikeus pidempään vuosilomaan. Arvio edellyttää tietoja palvelussuhteesta ja "
        "muista soveltamisedellytyksistä."
    ),
    "final_employment_temporal_sensitivity_025": (
        "Pelkästään tästä lainkohdasta ei voi varmasti ratkaista, onko työntekijällä juuri tässä tilanteessa "
        "oikeus tilapäiseen hoitovapaaseen. Arvio edellyttää tarkempia tietoja esimerkiksi lapsen iästä, "
        "sairastumisesta ja tilanteen tosiseikoista."
    ),
    "final_employment_temporal_sensitivity_031": (
        "Pelkästään tästä lainkohdasta ei voi varmasti ratkaista, onko hyvitysvaatimus vielä ajoissa juuri "
        "tässä tilanteessa. Tarvitaan tiedot menettelyn ajankohdasta ja siitä, onko kyse työhönottotilanteesta "
        "vai muusta syrjintätilanteesta."
    ),
    "final_employment_temporal_sensitivity_032": (
        "Työhönottotilanteessa hyvitysvaatimus on esitettävä vuoden kuluessa siitä, kun syrjäytetty työnhakija "
        "on saanut tiedon valintapäätöksestä."
    ),
    "final_employment_temporal_sensitivity_033": (
        "Hyvitystä tai syrjivän ehdon mitättömäksi julistamista on yleensä vaadittava kahden vuoden kuluessa "
        "syrjivästä menettelystä. Työhönottotilanteessa määräaika on vuoden mittainen siitä, kun hakija saa "
        "tiedon valintapäätöksestä."
    ),
}

HOUSING_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID = {
    "final_housing_fact_definition_001": "Milloin vuokranantaja saa tulla asuinhuoneistoon?",
    "final_housing_fact_definition_002": "Milloin vuokranantaja saa purkaa vuokrasopimuksen?",
    "final_housing_fact_definition_003": (
        "Milloin jälleenvuokralaisella on oikeus jatkaa vuokrasuhdetta, vaikka ensivuokrasuhde päättyy?"
    ),
    "final_housing_fact_definition_004": (
        "Mitä vuokranantajan on ilmoitettava oikeudestaan antaa huoneisto vuokralle?"
    ),
    "final_housing_fact_definition_005": "Milloin vuokralainen saa purkaa vuokrasopimuksen heti?",
    "final_housing_fact_definition_006": "Mihin sopimuksiin tätä lakia sovelletaan?",
    "final_housing_fact_definition_007": (
        "Mitä oikeuksia toiminnantarkastajalla on tietojen ja avun saamiseen?"
    ),
    "final_housing_fact_definition_008": (
        "Milloin asunto-osakeyhtiöstä tulee osakkeenomistajistaan erillinen oikeushenkilö?"
    ),
    "final_housing_fact_definition_009": (
        "Milloin osakkeenomistaja voi ajaa kannetta yhtiön hyväksi?"
    ),
    "final_housing_fact_definition_010": (
        "Milloin myyjällä on takautumisoikeus rakentamisvirheestä vastuussa olevaa elinkeinonharjoittajaa kohtaan?"
    ),
    "final_housing_fact_definition_011": (
        "Mitä perustajaosakkaan on tehtävä, jotta osaketta koskeva oikeustoimi rekisteröidään?"
    ),
    "final_housing_fact_definition_012": (
        "Mitä tietoja asumisoikeusyhteisön on annettava käyttövastikkeen perusteista?"
    ),
    "final_housing_fact_definition_013": (
        "Kenellä on oikeus saada asumisoikeusyhteisöltä tietoja ja mistä asioista?"
    ),
    "final_housing_fact_definition_014": (
        "Mitä hankintoja valtion tukeman asumisoikeusyhteisön on kilpailutettava?"
    ),
    "final_housing_fact_definition_015": (
        "Mitä valtion tukemilla ja vapaarahoitteisilla asumisoikeusasunnoilla tarkoitetaan?"
    ),
    "final_housing_fact_definition_016": (
        "Miten asumisoikeusyhteisön on varauduttava asumisoikeuksien lunastukseen?"
    ),
    "final_housing_fact_definition_017": (
        "Milloin asumisoikeusyhteisö saa purkaa asumisoikeussopimuksen?"
    ),
    "final_housing_fact_definition_018": (
        "Milloin hakijalla katsotaan olevan tarve asumisoikeusasunnolle?"
    ),
    "final_housing_fact_definition_019": (
        "Mitä Valtiokonttori saa periä lainansaajalta takautumisoikeuden perusteella?"
    ),
    "final_housing_fact_definition_020": (
        "Mitä tietoja luotonantajan on annettava Valtiokonttorille?"
    ),
    "final_housing_fact_definition_021": "Mitä keskeisiä käsitteitä tässä laissa määritellään?",
    "final_housing_fact_definition_022": "Mihin tilanteisiin tätä lakia sovelletaan?",
    "final_housing_fact_definition_023": (
        "Mitä tietoja lainansaajan on annettava Valtiokonttorille?"
    ),
    "final_housing_fact_definition_024": "Kuka voi olla asuntosäästäjä?",
    "final_housing_fact_definition_025": (
        "Miten yhteisen asuntosäästösopimuksen talletukset voidaan jakaa?"
    ),
    "final_housing_fact_definition_026": (
        "Miten takauskorvausta haetaan ja milloin hakemus on tehtävä?"
    ),
    "final_housing_fact_definition_027": (
        "Mitä Valtiokonttori saa periä lainansaajalta takautumisoikeuden perusteella?"
    ),
    "final_housing_fact_definition_028": (
        "Mitä tietoja luotonantajan on annettava Valtiokonttorille valtiontakausta varten?"
    ),
    "final_housing_fact_definition_029": "Mitä keskeisiä käsitteitä tässä laissa määritellään?",
    "final_housing_fact_definition_030": "Mihin tilanteisiin tätä lakia sovelletaan?",
    "final_housing_fact_definition_031": (
        "Mitä tietoja lainansaajan on annettava Valtiokonttorille?"
    ),
    "final_housing_fact_definition_032": (
        "Miten takauskorvausta haetaan ja milloin hakemus on tehtävä?"
    ),
    "final_housing_fact_definition_033": "Milloin takausmaksu peritään ja kuka sen maksaa?",
    "final_housing_grounded_answer_001": (
        "Miten palkkaetuasuntoa koskeva vuokrasuhde jäsentyy tämän säännöksen mukaan?"
    ),
    "final_housing_grounded_answer_002": (
        "Kuinka nopeasti työsuhdeasunnon vuokralainen saa irtisanoa sopimuksen?"
    ),
    "final_housing_grounded_answer_003": (
        "Milloin vuokranantaja saa purkaa jälleenvuokrasopimuksen ensivuokralaisen sijasta?"
    ),
    "final_housing_grounded_answer_004": (
        "Saako osakkeenomistaja tehdä muutostyön osakehuoneistossa?"
    ),
    "final_housing_grounded_answer_005": (
        "Mitä tietoja osakkeenomistaja voi vaatia yhtiökokouksessa?"
    ),
    "final_housing_grounded_answer_006": "Mitä jakautumisessa tapahtuu yhtiön varoille ja veloille?",
    "final_housing_grounded_answer_007": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, mitä osakepääoman korotuksen rekisteröinnissä "
        "juuri tässä tilanteessa tapahtuu?"
    ),
    "final_housing_grounded_answer_008": (
        "Missä asioissa asukkaalla on oikeus osallistua yhtiökokoukseen?"
    ),
    "final_housing_grounded_answer_009": "Mitä sulautumisen rekisteröinti aiheuttaa?",
    "final_housing_grounded_answer_010": (
        "Miten osakkeenomistajalle on ilmoitettava osakemerkintäoikeudesta?"
    ),
    "final_housing_grounded_answer_011": (
        "Miten kunnossapitovastuu jakautuu yhtiön ja osakkeenomistajan välillä tämän säännöksen perusteella?"
    ),
    "final_housing_grounded_answer_012": (
        "Millä edellytyksillä uusi omistaja saa hallintaansa yhtiön hallintaan otetun osakehuoneiston?"
    ),
    "final_housing_grounded_answer_013": (
        "Kenellä on etuoikeus uusiin osakkeisiin osakeannissa?"
    ),
    "final_housing_grounded_answer_014": (
        "Millaiseen korvaukseen myyjällä on oikeus, jos kauppa purkautuu ostajan maksuviivästyksen vuoksi?"
    ),
    "final_housing_grounded_answer_015": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, kuinka paljon ostaja saa juuri tässä "
        "tilanteessa pidättyä maksusta?"
    ),
    "final_housing_grounded_answer_016": (
        "Milloin ostaja saa pidättyä maksusta ennen hallinnan luovutusta?"
    ),
    "final_housing_grounded_answer_017": (
        "Milloin ostaja saa purkaa kaupan myyjän viivästyksen vuoksi?"
    ),
    "final_housing_grounded_answer_018": (
        "Miltä taholta myyjä voi vaatia korvausta, jos virhevastuu perustuu asuntoyhteisön antamiin tietoihin?"
    ),
    "final_housing_grounded_answer_019": (
        "Milloin myyjällä on oikeus vahingonkorvaukseen ostajan maksuviivästyksen vuoksi?"
    ),
    "final_housing_grounded_answer_020": (
        "Millaiseen vahingonkorvaukseen ostajalla on oikeus asunnon virheen vuoksi?"
    ),
    "final_housing_grounded_answer_021": (
        "Milloin myyjä saa torjua ostajan vaatimuksen virheen oikaisusta?"
    ),
    "final_housing_grounded_answer_022": (
        "Mihin menoihin käyttövastikkeita saa käyttää valtion tukemassa asumisoikeuskohteessa?"
    ),
    "final_housing_grounded_answer_023": (
        "Mitä oikeuksia yhteistyöelimellä on asumisoikeusyhteisössä?"
    ),
    "final_housing_grounded_answer_024": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, kuka voi juuri tässä tapauksessa olla "
        "asumisoikeustalon omistaja?"
    ),
    "final_housing_grounded_answer_025": (
        "Millainen yhteistyöelin asumisoikeusyhteisössä on oltava?"
    ),
    "final_housing_grounded_answer_026": (
        "Mitä valvonta- ja tarkastusoikeuksia ARA:lla ja Valtiokonttorilla on?"
    ),
    "final_housing_grounded_answer_027": (
        "Mitä oikeuksia asukastoimikunnalla on asumisoikeuskohteessa?"
    ),
    "final_housing_grounded_answer_028": (
        "Miten asumisoikeustalon luovutushinnan enimmäismäärä määräytyy?"
    ),
    "final_housing_grounded_answer_029": (
        "Mitä asumisoikeusmaksun palautukseen kuuluu?"
    ),
    "final_housing_grounded_answer_030": (
        "Mitä tehtäviä Valtiokonttorille kuuluu tässä laissa?"
    ),
    "final_housing_grounded_answer_031": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, millä ehdoilla korkotukilaina voidaan "
        "siirtää toiseen luottolaitokseen juuri tässä tilanteessa?"
    ),
    "final_housing_grounded_answer_032": (
        "Mitä tehtäviä Valtiokonttorille kuuluu tässä laissa?"
    ),
    "final_housing_grounded_answer_033": (
        "Millainen ensisijainen vakuus asuntolainalla on oltava?"
    ),
}

HOUSING_GOLD_ANSWER_OVERRIDES_BY_ID = {
    "final_housing_fact_definition_001": (
        "Vuokralaisen on viivytyksettä sopivana aikana päästettävä vuokranantaja huoneistoon, "
        "jotta tämä voi valvoa sen kuntoa ja hoitoa."
    ),
    "final_housing_fact_definition_002": (
        "Vuokranantaja saa purkaa vuokrasopimuksen, jos vuokralainen esimerkiksi jättää vuokran maksamatta, "
        "luovuttaa huoneiston vastoin lakia, käyttää sitä väärin, viettää häiritsevää elämää, hoitaa sitä "
        "huonosti tai rikkoo terveyttä tai järjestystä koskevia sääntöjä."
    ),
    "final_housing_fact_definition_003": (
        "Jälleenvuokralainen saa jatkaa vuokrasuhdetta, jos ensivuokrasuhde päättyy pykälässä luetelluista syistä "
        "eikä vuokranantajalla ole muuta perustetta purkaa jälleenvuokrasopimusta."
    ),
    "final_housing_fact_definition_004": (
        "Vuokranantajan on ilmoitettava, mihin hänen oikeutensa antaa huoneisto tai sen osa vuokralle perustuu "
        "tai mikä sitä rajoittaa."
    ),
    "final_housing_fact_definition_005": (
        "Vuokralainen saa purkaa vuokrasopimuksen heti, jos huoneiston käyttäminen sovittuun tarkoitukseen "
        "aiheuttaa ilmeistä vaaraa hänen, hänen kotiväkensä tai palveluksessaan olevan terveydelle."
    ),
    "final_housing_fact_definition_006": (
        "Lakia sovelletaan sopimukseen, jolla rakennus tai huoneisto vuokrataan toiselle käytettäväksi asumiseen. "
        "Käyttötarkoitus määräytyy huoneiston sovitun pääasiallisen käytön perusteella."
    ),
    "final_housing_fact_definition_007": (
        "Hallituksen ja isännöitsijän on annettava toiminnantarkastajalle tarkastuksen tekemiseen tarvittava "
        "tilaisuus, selvitys ja apu."
    ),
    "final_housing_fact_definition_008": (
        "Asunto-osakeyhtiö on osakkeenomistajistaan erillinen oikeushenkilö, joka syntyy rekisteröinnillä."
    ),
    "final_housing_fact_definition_009": (
        "Osakkeenomistaja voi ajaa kannetta yhtiön hyväksi, jos on todennäköistä, ettei yhtiö itse huolehdi "
        "vaatimuksesta ja jos kanteen tueksi on vähintään yksi kymmenesosa osakkeista tai jos vaatimuksen "
        "toteuttamatta jättäminen olisi yhdenvertaisuusperiaatteen vastaista."
    ),
    "final_housing_fact_definition_010": (
        "Jos myyjä joutuu vastuuseen rakentamis- tai korjausvirheestä, hän voi vaatia korvausta virheestä "
        "vastuussa olevalta urakoitsijalta tai muulta elinkeinonharjoittajalta, vaikka ei olisi tähän "
        "sopimussuhteessa."
    ),
    "final_housing_fact_definition_011": (
        "Perustajaosakkaan on viipymättä toimitettava turva-asiakirjojen säilyttäjälle tiedoksi osaketta "
        "koskeva kauppasopimus tai panttaussitoumus alkuperäisenä tai oikeaksi todistettuna jäljennöksenä."
    ),
    "final_housing_fact_definition_012": (
        "Asumisoikeusyhteisön on annettava tiedot käyttövastikkeen määräytymisestä, tasauksesta, jyvityksestä, "
        "tasauksen vaikutuksesta ja käyttövastikkeilla kerättyjen varojen käytöstä. Tiedot annetaan "
        "asukaskokouksessa ja yhteistyöelimelle."
    ),
    "final_housing_fact_definition_013": (
        "Asukaskokouksella, yhteistyöelimellä ja asukastoimikunnalla on oikeus saada asumisoikeusyhteisöltä "
        "tai sen edustajalta oikeuksiensa käyttämiseksi tarpeelliset tiedot."
    ),
    "final_housing_fact_definition_014": (
        "Valtion tukeman asumisoikeusyhteisön on kilpailutettava arvoltaan merkittävimmät isännöinti-, hallinto-, "
        "huolto- ja muut kiinteistönhoitopalvelut sekä kunnossapitotyöt, jotka rahoitetaan käyttövastikkeilla."
    ),
    "final_housing_fact_definition_015": (
        "Valtion tukemilla asumisoikeusasunnoilla tarkoitetaan asuntoja, joiden rakentamista, hankintaa tai "
        "perusparantamista on rahoitettu laissa tarkoitetulla valtion tuella. Vapaarahoitteisilla "
        "asumisoikeusasunnoilla tarkoitetaan muuta kuin näin rahoitettua asumisoikeusasuntoa."
    ),
    "final_housing_fact_definition_016": (
        "Asumisoikeusyhteisön on huolehdittava siitä, että asumisoikeuksien lunastamiseen on käytettävissä varoja "
        "velkojien oikeuksia loukkaamatta."
    ),
    "final_housing_fact_definition_017": (
        "Asumisoikeusyhteisö saa purkaa sopimuksen, jos asumisoikeuden haltija esimerkiksi laiminlyö maksut, "
        "luovuttaa huoneiston vastoin lakia, käyttää sitä väärin, viettää häiritsevää elämää, laiminlyö "
        "huolehtimisvelvollisuutensa tai rikkoo terveyttä tai järjestystä koskevia määräyksiä."
    ),
    "final_housing_fact_definition_018": (
        "Hakijalla ei katsota olevan asumisoikeusasunnon tarvetta, jos hänellä tai hänen täysi-ikäisellä "
        "perheenjäsenellään on hakualueella sopiva omistusasunto tai niin paljon varallisuutta, että perhe "
        "voi rahoittaa vähintään puolet vastaavan asunnon hinnasta."
    ),
    "final_housing_fact_definition_019": (
        "Valtiokonttorilla on oikeus periä lainansaajalta valtiontakauksen perusteella maksettu korvaus sekä "
        "sille viivästyskorkoa korvauksen suorittamisesta lukien."
    ),
    "final_housing_fact_definition_020": (
        "Luotonantajan on annettava Valtiokonttorille valvonnan, korkotuen ja valtiontakauksen kannalta "
        "tarpeelliset tiedot lainansaajasta, asunnosta, vakuudesta, lainasta, maksuviivästyksistä, "
        "luovutuksista ja lainan erääntymisestä."
    ),
    "final_housing_fact_definition_021": (
        "Pykälässä määritellään muun muassa asunto, luotonantaja, asuntosäästösopimus, vastaantulolaina, "
        "korkotukilaina ja valtiontakauslaina."
    ),
    "final_housing_fact_definition_022": (
        "Lakia sovelletaan Suomessa sijaitsevan ensiasunnon hankintaa varten tehtävään asuntosäästösopimukseen "
        "sekä sitä varten myönnettävään korkotukilainaan ja valtiontakaukseen."
    ),
    "final_housing_fact_definition_023": (
        "Lainansaajan on pyydettäessä annettava Valtiokonttorille valvonnan ja korkotukien sekä "
        "valtiontakausten hallinnoinnin kannalta välttämättömät tiedot ja selvitykset."
    ),
    "final_housing_fact_definition_024": (
        "Asuntosäästäjäksi voi ryhtyä 18 vuotta täyttänyt henkilö. Myös 15 vuotta täyttänyt voi ryhtyä "
        "asuntosäästäjäksi, jos talletukset tehdään varoista, joista hänellä on oikeus määrätä."
    ),
    "final_housing_fact_definition_025": (
        "Yhteisen asuntosäästösopimuksen tehneet asuntosäästäjät voivat sopia luottolaitoksen kanssa "
        "talletusten jakamisesta."
    ),
    "final_housing_fact_definition_026": (
        "Valtiokonttori maksaa takauskorvauksen luotonantajan hakemuksesta valtion varoista. Hakemus on "
        "tehtävä viimeistään kolmen kuukauden kuluessa takauksen erääntymisestä."
    ),
    "final_housing_fact_definition_027": (
        "Valtiokonttorilla on oikeus periä lainansaajalta valtiontakauksen perusteella maksettu korvaus "
        "sekä sille viivästyskorkoa korvauksen suorittamisesta lukien. Takautumisoikeudesta on tehtävä "
        "merkintä lainasopimukseen."
    ),
    "final_housing_fact_definition_028": (
        "Luotonantajan on annettava Valtiokonttorille valvonnan ja valtiontakauksen kannalta tarpeelliset "
        "tiedot lainansaajasta, asunnosta, vakuudesta, lainasta, maksuviivästyksistä, luovutuksista ja "
        "lainan erääntymisestä."
    ),
    "final_housing_fact_definition_029": (
        "Pykälässä määritellään muun muassa asunto, luotonantaja, omistusasuntolaina ja valtiontakauslaina."
    ),
    "final_housing_fact_definition_030": (
        "Lakia sovelletaan Suomessa sijaitsevan asunnon hankintaan myönnettävän asuntolainan valtiontakaukseen."
    ),
    "final_housing_fact_definition_031": (
        "Lainansaajan on pyydettäessä annettava Valtiokonttorille valvonnan ja valtiontakausten hallinnoinnin "
        "kannalta välttämättömät tiedot ja selvitykset."
    ),
    "final_housing_fact_definition_032": (
        "Valtiokonttori maksaa takauskorvauksen luotonantajan hakemuksesta valtion varoista. Hakemus on "
        "tehtävä viimeistään kolmen kuukauden kuluessa takauksen erääntymisestä."
    ),
    "final_housing_fact_definition_033": (
        "Valtiontakauksesta peritään lainansaajalta luotonantajan välityksellä takausmaksu lainan tai sen "
        "ensimmäisen erän nostamisen yhteydessä. Maksun tarkemmasta suuruudesta säädetään asetuksella."
    ),
    "final_housing_grounded_answer_001": (
        "Jos vuokranantaja on antanut työnantajalle luvan käyttää huoneistoa palkkaetuasuntona, "
        "vuokranantajan ja työnantajan suhteessa sovelletaan ensivuokrasuhdetta koskevia säännöksiä ja "
        "työnantajan sekä työntekijän suhteessa jälleenvuokrasuhdetta koskevia säännöksiä."
    ),
    "final_housing_grounded_answer_002": (
        "Työsuhdeasunnon vuokralainen saa irtisanoa sopimuksen päättymään 14 päivän kuluttua irtisanomisesta "
        "tai ilman irtisanomisaikaa samanaikaisesti työ- tai virkasuhteen päättymisen kanssa."
    ),
    "final_housing_grounded_answer_003": (
        "Jos ensivuokralaisella on oikeus purkaa jälleenvuokrasopimus, vuokranantaja saa käyttää samaa "
        "purkamisoikeutta. Poikkeuksena on tilanne, jossa purkamisperusteena on jälleenvuokralaisen "
        "vuokranmaksun laiminlyönti."
    ),
    "final_housing_grounded_answer_004": (
        "Osakkeenomistaja saa tehdä osakehuoneistossa muutoksia omalla kustannuksellaan, kunhan muutos on "
        "yhtiöjärjestyksessä määrätyn käyttötarkoituksen mukainen."
    ),
    "final_housing_grounded_answer_005": (
        "Osakkeenomistaja voi vaatia yhtiökokouksessa tarkempia tietoja asioista, jotka voivat vaikuttaa "
        "käsiteltävän asian arviointiin. Tilinpäätöstä käsiteltäessä tiedonsaantioikeus koskee myös yhtiön "
        "taloudellista asemaa yleisemmin."
    ),
    "final_housing_grounded_answer_006": (
        "Jakautumisen rekisteröinnissä jakautuvan yhtiön varat ja velat siirtyvät vastaanottaville yhtiöille "
        "ilman selvitysmenettelyä. Osittaisjakautumisessa siirtyvät vain jakautumissuunnitelmassa jaetut "
        "varat ja velat."
    ),
    "final_housing_grounded_answer_008": (
        "Asukkailla on oikeus osallistua yhtiökokoukseen, jos siellä käsitellään järjestyssääntöjä, "
        "yhteisten tilojen käyttöä tai sellaista kunnossapitoa tai uudistamista, joka vaikuttaa olennaisesti "
        "huoneiston tai yhteisten tilojen käyttöön. Tällaisissa asioissa heillä on myös puheoikeus."
    ),
    "final_housing_grounded_answer_009": (
        "Sulautumisen täytäntöönpanon rekisteröinti siirtää sulautuvan yhtiön varat ja velat "
        "vastaanottavalle yhtiölle. Samalla sulautuva yhtiö purkautuu, ja kombinaatiosulautumisessa "
        "vastaanottava yhtiö syntyy."
    ),
    "final_housing_grounded_answer_010": (
        "Osakkeenomistajalle, jolla on oikeus osakemerkintään, on ilmoitettava päätöksestä ennen merkintäajan "
        "alkua samalla tavalla kuin kutsu yhtiökokoukseen toimitetaan. Samalla on kerrottava, miten ja missä "
        "ajassa oikeutta on käytettävä."
    ),
    "final_housing_grounded_answer_011": (
        "Kunnossapitovastuu jakautuu yhtiön ja osakkeenomistajien kesken lain ja yhtiöjärjestyksen mukaan. "
        "Yhtiökokous voi tietyin edellytyksin päättää, että osakkaalle kuuluva työ tehdään yhtiön "
        "kustannuksella, jos se on taloudellisesti tarkoituksenmukaista eikä loukkaa yhdenvertaisuutta."
    ),
    "final_housing_grounded_answer_012": (
        "Uusi omistaja saa hallintaansa yhtiön hallintaan otetun huoneiston maksettuaan erääntyneet erät, "
        "joihin huoneistosta saatavaa vuokraa voitaisiin käyttää. Jos huoneisto on jo vuokrattu, vuokraoikeuden "
        "sitovuus määräytyy vuokralainsäädännön mukaan."
    ),
    "final_housing_grounded_answer_013": (
        "Osakeannissa osakkeenomistajilla on etuoikeus uusiin osakkeisiin samassa suhteessa kuin he ennestään "
        "omistavat yhtiön osakkeita, jollei yhtiöjärjestyksessä määrätä toisin."
    ),
    "final_housing_grounded_answer_014": (
        "Jos kauppa purkautuu ostajan maksuviivästyksen vuoksi tai ostaja peruuttaa kaupan laissa säädetyllä "
        "perusteella, myyjä voi saada korvauksen uudelleen myynnin kustannuksista, erityisistä sopimus- ja "
        "täyttämiskuluista sekä muusta kohtuullisesta vahingosta."
    ),
    "final_housing_grounded_answer_016": (
        "Ostaja saa pidättyä maksusta ennen hallinnan luovutusta, jos on perusteltua syytä olettaa "
        "luovutuksen viivästyvän eikä myyjä osoita pystyvänsä täyttämään sopimusta ajoissa tai ettei vakuus "
        "riitä turvaamaan ostajan oikeuksia. Sama oikeus on myös silloin, jos hallintaa tai laissa tarkoitettuja "
        "asiakirjoja ei ole luovutettu eräpäivänä."
    ),
    "final_housing_grounded_answer_017": (
        "Ostaja saa purkaa kaupan, jos myyjän viivästyksestä aiheutuu hänelle olennaista haittaa eikä purkaminen "
        "ole kohtuutonta. Lisäksi ostajalla on oikeus vahingonkorvaukseen laissa säädetyin edellytyksin."
    ),
    "final_housing_grounded_answer_018": (
        "Myyjä voi vaatia korvausta siltä asuntoyhteisöltä tai henkilöltä, jolta virhevastuuseen johtanut tieto "
        "on peräisin, ellei tämä osoita toimineensa huolellisesti. Jos myyjä itse on ollut huolimaton tietoa "
        "antaessaan, korvausta voidaan sovitella."
    ),
    "final_housing_grounded_answer_019": (
        "Myyjällä on oikeus vahingonkorvaukseen ostajan maksuviivästyksen vuoksi, ellei ostaja osoita "
        "viivästyksen johtuneen sellaisesta esteestä, jota hän ei kohtuudella voinut välttää tai voittaa."
    ),
    "final_housing_grounded_answer_020": (
        "Ostajalla on oikeus korvaukseen vahingosta, jonka hän kärsii asunnon virheen vuoksi. Välillinen "
        "vahinko on kuitenkin korvattava vain, jos virhe tai vahinko johtuu myyjän huolimattomuudesta."
    ),
    "final_housing_grounded_answer_021": (
        "Ostaja saa vaatia virheen korjaamista ilman kustannuksia, mutta myyjä voi torjua vaatimuksen, "
        "jos oikaisun kustannukset olisivat kohtuuttoman suuret verrattuna virheen merkitykseen ostajalle."
    ),
    "final_housing_grounded_answer_022": (
        "Käyttövastikkeilla saa kattaa vain pykälässä erikseen luetellut hyväksyttävät menot, kuten "
        "rakentamisen, hankinnan, ylläpidon, hallinnoinnin ja tietyt varautumiset. Rahoitusylijäämä tai "
        "alijäämä on otettava huomioon seuraavien vuosien käyttövastikkeita määrättäessä."
    ),
    "final_housing_grounded_answer_023": (
        "Yhteistyöelimellä on oikeus osallistua esimerkiksi talousarvion, käyttövastikkeiden, "
        "korjaus- ja rahoitussuunnitelmien, hoitojärjestelmän ja kilpailutusten valmisteluun sekä "
        "antaa niistä lausuntoja. Sillä on myös päätösvaltaa pykälässä erikseen luetelluissa "
        "asukashallintoa koskevissa asioissa."
    ),
    "final_housing_grounded_answer_025": (
        "Asumisoikeusyhteisössä on oltava koko asumisoikeustalokantaa koskevia asukashallintoasioita varten "
        "yhteistyöelin. Se voi antaa suosituksia myös asioissa, joissa sillä ei ole päätösvaltaa."
    ),
    "final_housing_grounded_answer_026": (
        "Asumisen rahoitus- ja kehittämiskeskus ja Valtiokonttori valvovat laissa tarkoitettujen "
        "valtion tukemien asumisoikeusasuntojen sääntöjen noudattamista. Niillä on oikeus saada "
        "salassapitosäännösten estämättä valvonnan kannalta välttämättömät asiakirjat ja ottaa niistä "
        "tarvittavat jäljennökset."
    ),
    "final_housing_grounded_answer_027": (
        "Asukastoimikunnalla on oikeus osallistua muun muassa talousarvion, käyttövastikkeiden, "
        "korjausten, huoltosopimusten ja muiden asumisoikeuskohdetta koskevien asioiden valmisteluun "
        "sekä tehdä niistä esityksiä ja päätöksiä pykälässä säädetyssä laajuudessa."
    ),
    "final_housing_grounded_answer_028": (
        "Asumisoikeustalon luovutushinta saa olla enintään luovuttajan hankinta-arvon rahoittamiseksi "
        "suorittama määrä rakennuskustannusindeksillä tarkistettuna. Lisäksi luovuttaja saa "
        "vastattavakseen jäävän osuuden lainoista tai niiden sijasta otetuista hyväksytyistä lainoista."
    ),
    "final_housing_grounded_answer_029": (
        "Kun asumisoikeuden haltija luopuu asumisoikeudesta, hänelle palautetaan alkuperäinen "
        "asumisoikeusmaksu, siihen tehty indeksitarkistus sekä kohtuullisten parannusten arvo "
        "pykälässä säädetyllä tavalla."
    ),
    "final_housing_grounded_answer_030": (
        "Valtiokonttorin tehtävänä on tässä laissa tarkoitettuja asuntosäästämistä, korkotukea ja "
        "valtiontakausta koskeva neuvonta, ohjaus sekä tilastojen laatiminen ja julkaisu."
    ),
    "final_housing_grounded_answer_032": (
        "Valtiokonttorin tehtävänä on tässä laissa tarkoitettua valtiontakausta koskeva neuvonta, "
        "ohjaus sekä tilastojen laatiminen ja julkaisu."
    ),
    "final_housing_grounded_answer_033": (
        "Asuntolainalla on oltava ensisijaisena vakuutena lainoitettavan asunnon hallintaan oikeuttavat "
        "osakkeet tai osuudet, kiinnitys lainoitettavaan kiinteistöön tai muu yhtä turvaava esinevakuus. "
        "Vakuuden on oltava lainansaajan muita vastuita paremmalla etuoikeudella."
    ),
    "final_housing_scenario_application_002": (
        "Ensivuokralaisen on ilmoitettava jälleenvuokralaiselle oma vuokranantajansa ja ensivuokrasopimuksen "
        "ehdot sekä vuokranantajalleen jälleenvuokrasuhde ja jälleenvuokralainen. Myös vuokrasuhteen "
        "purkamisesta, irtisanomisesta tai muusta ilmoituksesta on heti ilmoitettava sille osapuolelle, "
        "johon toimenpidettä ei ole kohdistettu."
    ),
    "final_housing_scenario_application_007": (
        "Vuokranantaja saa purkaa sopimuksen, jos konkurssipesä ei vähintään kuukauden määräajassa ota "
        "vastuuta konkurssin jälkeisistä velvoitteista eikä vuokralainen aseta vakuutta samassa ajassa. "
        "Jos vakuus asetetaan ennen purkamisilmoituksen tiedoksisaantia, purkuoikeutta ei ole."
    ),
    "final_housing_scenario_application_016": (
        "Selvitysmiesten on annettava lopputilitys ilman aiheetonta viivytystä tehtävän päätyttyä. "
        "Sen on sisällettävä kertomus koko selvitysmenettelystä ja selostus yhtiön omaisuuden jaosta."
    ),
    "final_housing_scenario_application_021": (
        "Jollei toisin ole sovittu, myyjä vastaa asunnon hallinnan luovutusta edeltävään aikaan kohdistuvista "
        "vastikkeista, muista juoksevista tai ennen luovutusta syntyvistä kustannuksista sekä "
        "julkisoikeudellisista maksuista. Jos luovutus viivästyy ostajasta johtuvasta syystä, ostaja vastaa "
        "kustannuksista siitä ajankohdasta, jolloin luovutuksen olisi pitänyt tapahtua."
    ),
    "final_housing_scenario_application_022": (
        "Jollei toisin ole sovittu, myyjä vastaa asunnon hallinnan luovutusta edeltävään aikaan kohdistuvista "
        "vastikkeista, muista juoksevista tai ennen luovutusta syntyvistä kustannuksista sekä "
        "julkisoikeudellisista maksuista. Jos luovutus viivästyy ostajasta johtuvasta syystä, ostaja vastaa "
        "kustannuksista siitä ajankohdasta, jolloin luovutuksen olisi pitänyt tapahtua."
    ),
    "final_housing_scenario_application_024": (
        "Kun osake on jo myyty kuluttajalle, taloussuunnitelmassa ilmoitettuja velkoja tai muita vastuita "
        "saa lisätä vain, jos kaikki osakkeenostajat suostuvat muutokseen kirjallisesti tai jos kyse on "
        "laissa tarkoitetusta erityistilanteesta ja maksuvelvollisuuteen joutuvat ostajat suostuvat siihen."
    ),
    "final_housing_scenario_application_025": (
        "Jos ostaja ei täsmennä sovittua asunnon tai varusteiden ominaisuutta ajoissa, myyjä saa tehdä "
        "täsmennyksen tavalla, jonka voidaan olettaa olevan ostajan edun mukainen. Tästä on ilmoitettava "
        "ostajalle ja hänelle on annettava kohtuullinen aika muuttaa täsmennystä."
    ),
    "final_housing_scenario_application_028": (
        "Asumisoikeuden haltijalla on oikeus vapautukseen käyttövastikkeesta tai kohtuulliseen alennukseen "
        "siltä ajalta, jona huoneistoa ei viivästyksen tai puutteellisen kunnon vuoksi voitu käyttää tai "
        "jona sen kunto oli puutteellinen. Oikeutta ei kuitenkaan ole, jos syy kuuluu haltijan vastuulle."
    ),
    "final_housing_scenario_application_029": (
        "Käyttövastiketta on maksettava hallintaoikeuden kestoajalta ja myös sen päättymisen jälkeen, jos "
        "hallinta vielä jatkuu. Velvollisuus lakkaa, kun huoneisto luovutetaan uudelle asumisoikeuden tai "
        "muun oikeuden haltijalle, jollei muuta ole sovittu."
    ),
    "final_housing_scenario_application_031": (
        "Lunastuksiin saa käyttää 59 §:ssä tarkoitettuja varoja, aikaisempien tilikausien muuta omaa pääomaa "
        "sekä muita varoja. Indeksikorotuksen ja huoneistoparannuksen rahoitusosuuden palautukseen on "
        "ensisijaisesti käytettävä muuta omaa pääomaa tai muita varoja kuin asumisoikeusmaksut-erää."
    ),
    "final_housing_scenario_application_033": (
        "Valtion takausvastuun edellytyksenä on, että luotonantaja hoitaa lainaa lain, hyvän luotonmyöntötavan "
        "ja hyvän pankkitavan mukaisesti. Luotonantajan on myös valvottava valtion etua, kun vakuutena oleva "
        "omaisuus muutetaan rahaksi."
    ),
    "final_housing_temporal_sensitivity_006": (
        "Jakautumisesta päättävä yhtiökokous on pidettävä neljän kuukauden kuluessa jakautumissuunnitelman "
        "rekisteröimisestä, muuten jakautuminen raukeaa. Kokous on kuitenkin pidettävä viimeistään "
        "kuukautta ennen määräpäivää, elleivät oikeudenhaltijat ole luopuneet lunastusvaatimuksestaan."
    ),
    "final_housing_temporal_sensitivity_007": (
        "Sulautumisesta päättävä yhtiökokous on pidettävä neljän kuukauden kuluessa sulautumissuunnitelman "
        "rekisteröimisestä, muuten sulautuminen raukeaa. Kokous on kuitenkin pidettävä viimeistään "
        "kuukautta ennen määräpäivää, elleivät oikeudenhaltijat ole luopuneet lunastusvaatimuksestaan."
    ),
    "final_housing_temporal_sensitivity_011": (
        "Päätöksessä on ilmoitettava aika, jona osakkeet on tarjottava yhtiölle, tai päivä, jona lunastus "
        "toteutetaan, sekä vastikkeen maksuaika."
    ),
    "final_housing_temporal_sensitivity_018": (
        "Pelkästään tästä lainkohdasta ei voi varmasti sanoa, mikä muuttopäivä on juuri tässä tapauksessa, "
        "koska se riippuu sopimuksen päättymispäivästä ja siitä, osuvatko määräpäivät arkipyhiin tai "
        "muihin siirtopäiviin. Tarvitaan tarkat tiedot päättymisajankohdasta."
    ),
    "final_housing_temporal_sensitivity_021": (
        "Valtiontakausten enimmäismäärä sidotaan kulloinkin valtion talousarviossa vahvistettavaan määrään."
    ),
    "final_housing_temporal_sensitivity_025": (
        "Pelkästään tästä lainkohdasta ei voi varmasti sanoa, purkautuuko asuntosäästösopimus juuri tässä "
        "tilanteessa. Tarvitaan tiedot siitä, onko varoja nostettu ennenaikaisesti, onko asunto hankittu "
        "säästöaikana ilman väliaikaisrahoitusta tai onko väliaikaisrahoitusta jätetty muuttamatta "
        "vastaantulolainaksi määräajassa."
    ),
    "final_housing_temporal_sensitivity_026": (
        "Pykälä ei aseta korkotukilainalle määräaikaa, vaan se koskee korkotukilainan myöntämistä ja "
        "sen enimmäismäärää. Tarkemmista rajoista säädetään erikseen asetuksella."
    ),
    "final_housing_temporal_sensitivity_029": (
        "Valtiontakausten enimmäismäärä sidotaan kulloinkin valtion talousarviossa vahvistettavaan määrään."
    ),
    "final_housing_temporal_sensitivity_031": (
        "Pelkästään tästä siirtymäsäännöksestä ei voi varmasti sanoa, sovelletaanko poikkeusta juuri tähän "
        "lainansaajaan. Tarvitaan tieto siitä, onko asunto myyty ennen lain voimaantuloa."
    ),
    "final_housing_temporal_sensitivity_032": (
        "Takauskorvaushakemus on tehtävä viimeistään kolmen kuukauden kuluessa takauksen erääntymisestä. "
        "Jos hakemus tehdään myöhemmin, viivästyskorkoa maksetaan vasta hakemuksen vireilletulosta alkaen."
    ),
    "final_housing_temporal_sensitivity_033": (
        "Jos valtiontakauslainalla rahoitettu asunto myydään, uusi omistusasunto on ostettava kahden vuoden kuluessa."
    ),
}

HOUSING_SCENARIO_QUESTION_OVERRIDES_BY_ID = {
    "final_housing_scenario_application_001": (
        "Vuokralainen huomaa asunnossa vahingon tai puutteen. Mitä hänen on ilmoitettava vuokranantajalle ja kuinka nopeasti?"
    ),
    "final_housing_scenario_application_002": (
        "Jälleenvuokraan asuntoa eteenpäin. Kenelle mun pitää ilmoittaa siitä ja mitä tietoja mun pitää antaa?"
    ),
    "final_housing_scenario_application_003": (
        "Alivuokranantaja vuokraa osan huoneistosta eteenpäin. Mitä hänen on ilmoitettava alivuokralaiselle?"
    ),
    "final_housing_scenario_application_004": (
        "Voiko tämän yhden lainkohdan perusteella ratkaista varmasti, voidaanko määräaikainen vuokrasopimus irtisanoa juuri tässä tilanteessa?"
    ),
    "final_housing_scenario_application_005": (
        "Vuokranantaja haluaisi periä multa vuokraa useammalta kuukaudelta etukäteen. Milloin se on lain mukaan sallittua?"
    ),
    "final_housing_scenario_application_006": (
        "Alivuokranantajan oma hallintaoikeus päättyy. Milloin alivuokrasuhde päättyy ja mitä alivuokralaiselle on ilmoitettava?"
    ),
    "final_housing_scenario_application_007": (
        "Vuokralainen asetetaan konkurssiin. Milloin vuokranantaja saa purkaa vuokrasopimuksen?"
    ),
    "final_housing_scenario_application_008": (
        "Asunnossa on puutteita. Millaisessa kunnossa huoneiston pitää olla, jollei toisin ole sovittu?"
    ),
    "final_housing_scenario_application_009": (
        "Voiko tämän yhden lainkohdan perusteella ratkaista varmasti, onko juuri tämän varojen saajan palautettava yhtiöstä saamansa varat?"
    ),
    "final_housing_scenario_application_010": (
        "Osakkeenomistaja havaitsee vian, jonka korjaaminen kuuluu yhtiölle. Milloin siitä on ilmoitettava yhtiölle?"
    ),
    "final_housing_scenario_application_011": (
        "Mistä määräytyy, kuinka paljon mun pitää maksaa yhtiövastiketta?"
    ),
    "final_housing_scenario_application_012": (
        "Yhtiökokous alkaa eikä puheenjohtajaa ole vielä valittu. Kuka avaa kokouksen ja kuka valitsee puheenjohtajan?"
    ),
    "final_housing_scenario_application_013": (
        "Kuka antaa isännöitsijäntodistuksen, jos osakehuoneistosta pyydetään todistus?"
    ),
    "final_housing_scenario_application_014": (
        "Jos yhtiön oma pääoma näyttää menneen negatiiviseksi, voiko tämän pykälän perusteella yksin sanoa varmasti, mitä juuri nyt pitää tehdä?"
    ),
    "final_housing_scenario_application_015": (
        "Tilikausi on päättynyt. Mitä toiminnantarkastajan on annettava ja miten se on laadittava?"
    ),
    "final_housing_scenario_application_016": (
        "Selvitysmenettely on päättymässä. Mitä lopputilityksessä on oltava ja milloin se on annettava?"
    ),
    "final_housing_scenario_application_017": (
        "Voiko osakkeiden merkintähinnan maksaa muulla omaisuudella kuin rahalla?"
    ),
    "final_housing_scenario_application_018": (
        "Voidaanko osakkeiden merkintähinta maksaa apporttiomaisuudella tässä tilanteessa?"
    ),
    "final_housing_scenario_application_019": (
        "Asuntokauppa puretaan. Mitä myyjän on palautettava ostajalle?"
    ),
    "final_housing_scenario_application_020": (
        "Jos osa kauppahinnasta erääntyy jo ennen hallinnan luovutusta, voiko tämän yhden pykälän perusteella sanoa varmasti, onko maksuehto juuri tässä tapauksessa sallittu?"
    ),
    "final_housing_scenario_application_021": (
        "Kumpi vastaa asunnosta aiheutuvista kustannuksista ennen hallinnan luovutusta?"
    ),
    "final_housing_scenario_application_022": (
        "Kumpi vastaa uuden asunnon kustannuksista ennen hallinnan luovutusta?"
    ),
    "final_housing_scenario_application_023": (
        "Jos kauppa puretaan tai mä peruutan sen, mitä myyjän pitää palauttaa mulle?"
    ),
    "final_housing_scenario_application_024": (
        "Rakentamisvaiheen taloussuunnitelmaa halutaan muuttaa. Milloin velkojen tai muiden vastuiden lisääminen on sallittua?"
    ),
    "final_housing_scenario_application_025": (
        "Ostaja ei täsmennä sovittua asunnon yksityiskohtaa ajoissa. Mitä myyjä saa tehdä?"
    ),
    "final_housing_scenario_application_026": (
        "Voiko tämän yhden pykälän perusteella sanoa varmasti, onko säilyttäjän perimä palkkio juuri tässä tapauksessa kohtuullinen?"
    ),
    "final_housing_scenario_application_027": (
        "Jos kuluttaja peruuttaa kaupan, minkä sääntöjen mukaan peruuttamisen vaikutukset määräytyvät?"
    ),
    "final_housing_scenario_application_028": (
        "Milloin asumisoikeuden haltija saa alennusta käyttövastikkeesta tai vapautuksen siitä?"
    ),
    "final_housing_scenario_application_029": (
        "Milloin mun käyttövastikkeen maksuvelvollisuus loppuu, jos luovun asumisoikeudesta?"
    ),
    "final_housing_scenario_application_030": (
        "Voidaanko asumisoikeussopimuksessa poiketa laista asumisoikeuden haltijan vahingoksi?"
    ),
    "final_housing_scenario_application_031": (
        "Mitä varoja asumisoikeusyhteisö saa käyttää lunastussuorituksiin?"
    ),
    "final_housing_scenario_application_032": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, kuinka suuri lisäkorko juuri tässä asuntosäästösopimuksessa on maksettava?"
    ),
    "final_housing_scenario_application_033": (
        "Mitä luotonantajan on tehtävä valvoakseen valtion etua takauslainassa?"
    ),
}

HOUSING_TEMPORAL_QUESTION_OVERRIDES_BY_ID = {
    "final_housing_temporal_sensitivity_001": (
        "Kuinka pitkä alivuokrasopimuksen irtisanomisaika on eri osapuolille?"
    ),
    "final_housing_temporal_sensitivity_002": (
        "Miten lain mukainen määräaika lasketaan, jos sen viimeinen päivä osuu pyhäpäivään tai muuhun vastaavaan päivään?"
    ),
    "final_housing_temporal_sensitivity_003": (
        "Kuinka pitkä vuokranantajan irtisanomisaika on työsuhdeasunnossa eri tilanteissa?"
    ),
    "final_housing_temporal_sensitivity_004": (
        "Kuinka aikaisin ja viimeistään milloin yhtiökokouskutsu on toimitettava?"
    ),
    "final_housing_temporal_sensitivity_005": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, oliko etäosallistumista koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_housing_temporal_sensitivity_006": (
        "Kuinka pian jakautumisesta päättävä yhtiökokous on pidettävä jakautumissuunnitelman rekisteröinnistä?"
    ),
    "final_housing_temporal_sensitivity_007": (
        "Kuinka pian sulautumisesta päättävä yhtiökokous on pidettävä sulautumissuunnitelman rekisteröinnistä?"
    ),
    "final_housing_temporal_sensitivity_008": (
        "Kuinka nopeasti hallituksen on vuokrattava yhtiön hallintaan otettu osakehuoneisto?"
    ),
    "final_housing_temporal_sensitivity_009": (
        "Kuinka kauan ennen määräpäivää yhtiön on ilmoitettava velkojille jakautumisesta kirjallisesti?"
    ),
    "final_housing_temporal_sensitivity_010": (
        "Kuinka kauan ennen määräpäivää yhtiön on ilmoitettava velkojille sulautumisesta kirjallisesti?"
    ),
    "final_housing_temporal_sensitivity_011": (
        "Mikä ajankohta hankkimis- tai lunastamispäätöksessä on ilmoitettava?"
    ),
    "final_housing_temporal_sensitivity_012": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, oliko virheen oikaisun ajankohtaa koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_housing_temporal_sensitivity_013": (
        "Minkä ajankohdan perusteella asunnon virheellisyyttä arvioidaan?"
    ),
    "final_housing_temporal_sensitivity_014": (
        "Milloin vuositarkastus on järjestettävä?"
    ),
    "final_housing_temporal_sensitivity_015": (
        "Milloin ostajan on viimeistään ilmoitettava virheestä, jotta hän säilyttää oikeutensa vedota siihen?"
    ),
    "final_housing_temporal_sensitivity_016": (
        "Kuinka kauan vahingonkorvauskanteen nostamiseen on aikaa ja mikä on sen ehdoton takaraja?"
    ),
    "final_housing_temporal_sensitivity_017": (
        "Minkä ajankohdan perusteella virheellisyyttä arvioidaan käytetyn asunnon kaupassa?"
    ),
    "final_housing_temporal_sensitivity_018": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, mikä on muuttopäivä juuri tässä purkautumistilanteessa?"
    ),
    "final_housing_temporal_sensitivity_019": (
        "Kuinka pitkä vastaantulolainan laina-aika voi olla ja paljonko lyhennysvapaata voidaan myöntää?"
    ),
    "final_housing_temporal_sensitivity_020": (
        "Milloin asuntosäästäjä voi hankkia asunnon väliaikaisrahoituksella?"
    ),
    "final_housing_temporal_sensitivity_021": (
        "Mihin ajalliseen viitekehykseen valtiontakausten enimmäismäärä sidotaan tässä lainkohdassa?"
    ),
    "final_housing_temporal_sensitivity_022": (
        "Milloin asuntosäästötili suljetaan ja lisäkorko maksetaan?"
    ),
    "final_housing_temporal_sensitivity_023": (
        "Milloin tämä laki tulee voimaan ja mitä aikaisempia lakeja se kumoaa?"
    ),
    "final_housing_temporal_sensitivity_024": (
        "Kuinka monta kuukausittaista talletusta asuntosäästötilille on tehtävä?"
    ),
    "final_housing_temporal_sensitivity_025": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, purkautuuko asuntosäästösopimus juuri tässä tilanteessa?"
    ),
    "final_housing_temporal_sensitivity_026": (
        "Sisältyykö tähän lainkohtaan jokin määräaika korkotukilainalle?"
    ),
    "final_housing_temporal_sensitivity_027": (
        "Kuinka pitkään asunto voi olla korkotukiaikana tilapäisesti muussa kuin lainansaajan omassa käytössä?"
    ),
    "final_housing_temporal_sensitivity_028": (
        "Mihin ajankohtaan mennessä omarahoitusosuuden on täytyttävä?"
    ),
    "final_housing_temporal_sensitivity_029": (
        "Mihin ajalliseen viitekehykseen valtiontakausten enimmäismäärä sidotaan tässä lainkohdassa?"
    ),
    "final_housing_temporal_sensitivity_030": (
        "Milloin tämä laki tulee voimaan ja mitä lakia se kumoaa?"
    ),
    "final_housing_temporal_sensitivity_031": (
        "Voiko tämän yhden siirtymäsäännöksen perusteella sanoa varmasti, sovelletaanko kahden vuoden poikkeusta juuri tähän lainansaajaan?"
    ),
    "final_housing_temporal_sensitivity_032": (
        "Missä määräajassa takauskorvaushakemus on tehtävä?"
    ),
    "final_housing_temporal_sensitivity_033": (
        "Kuinka pitkän ajan kuluessa uusi omistusasunto on ostettava, jos valtiontakauslainalla rahoitettu asunto myydään?"
    ),
}

HOUSING_TEMPORAL_PREFERRED_CHUNK_BY_ID = {
    "final_housing_temporal_sensitivity_032": "340_2025_sec012_chunk01",
    "final_housing_temporal_sensitivity_033": "340_2025_sec008_chunk01",
}

WELFARE_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID = {
    "final_welfare_fact_definition_001": "Milloin henkilöllä on oikeus toimeentulotukeen?",
    "final_welfare_fact_definition_002": (
        "Kenellä on velvollisuus antaa toimeentulotukeen vaikuttavat välttämättömät tiedot?"
    ),
    "final_welfare_fact_definition_003": "Mikä toimeentulotuen tarkoitus on?",
    "final_welfare_fact_definition_004": (
        "Miten toimielimen tiedonsaantioikeudesta ja salassapidosta säädetään tässä kohdassa?"
    ),
    "final_welfare_fact_definition_005": (
        "Millä perusteilla toimeentulotukea voidaan periä takaisin?"
    ),
    "final_welfare_fact_definition_006": (
        "Milloin toimeentulotuki voidaan periä takaisin ja mitä takaisinperinnältä suojataan?"
    ),
    "final_welfare_fact_definition_007": "Miltä ajalta toimeentulotuki määrätään?",
    "final_welfare_fact_definition_008": (
        "Miten toimeentulotuen perusosan suuruus määräytyy eri henkilöryhmille?"
    ),
    "final_welfare_fact_definition_009": "Kenellä on oikeus soviteltuun työttömyysetuuteen?",
    "final_welfare_fact_definition_010": (
        "Kenellä on oikeus saada tämän lain toimeenpanoa varten välttämättömiä tietoja?"
    ),
    "final_welfare_fact_definition_011": (
        "Mitä keskeisiä etuuksia tai käsitteitä tässä laissa määritellään?"
    ),
    "final_welfare_fact_definition_012": "Kenellä on oikeus työmarkkinatukeen?",
    "final_welfare_fact_definition_013": (
        "Milloin Kansaneläkelaitos tai työttömyyskassa saa luovuttaa tietoja oma-aloitteisesti?"
    ),
    "final_welfare_fact_definition_014": (
        "Milloin merialalla työskentelevällä on oikeus ansiopäivärahaan lisävakuutuksen perusteella?"
    ),
    "final_welfare_fact_definition_015": (
        "Mitä tietoja hoito- ja rangaistuslaitosten sekä oikeusturvakeskuksen on annettava?"
    ),
    "final_welfare_fact_definition_016": "Mihin sosiaalihuoltoon tätä lakia sovelletaan?",
    "final_welfare_fact_definition_017": (
        "Mitkä muutoksenhakuelimet käsittelevät tämän lain mukaisia asioita?"
    ),
    "final_welfare_fact_definition_018": "Milloin leskellä on oikeus leskeneläkkeeseen?",
    "final_welfare_fact_definition_019": "Kenellä on oikeus työkyvyttömyyseläkkeeseen?",
    "final_welfare_fact_definition_020": "Kenellä on oikeus lapsikorotukseen?",
    "final_welfare_fact_definition_021": "Kenellä on oikeus lapseneläkkeeseen?",
    "final_welfare_fact_definition_022": "Milloin henkilöllä on oikeus vanhuuseläkkeeseen?",
    "final_welfare_fact_definition_023": (
        "Milloin työttömyyspäivärahaa saava voi saada vanhuuseläkkeen?"
    ),
    "final_welfare_fact_definition_024": "Mitä valvontaoikeuksia Kansaneläkelaitoksella on?",
    "final_welfare_fact_definition_025": (
        "Mitä tietoja leskeneläkehakemuksessa on ilmoitettava?"
    ),
    "final_welfare_fact_definition_026": (
        "Mitä tietoja lapseneläkehakemuksessa on ilmoitettava?"
    ),
    "final_welfare_fact_definition_027": "Kehen vammaispalvelulakia sovelletaan?",
    "final_welfare_fact_definition_028": (
        "Milloin lapsella tai nuorella on oikeus jälkihuoltoon?"
    ),
    "final_welfare_fact_definition_029": "Mikä lastensuojelulain tarkoitus on?",
    "final_welfare_fact_definition_030": (
        "Kenellä on velvollisuus tehdä lastensuojeluilmoitus?"
    ),
    "final_welfare_fact_definition_031": (
        "Mistä lastensuojeluasioissa saa hakea muutosta?"
    ),
    "final_welfare_fact_definition_032": (
        "Milloin lapsi on otettava huostaan ja hänelle on järjestettävä sijaishuolto?"
    ),
    "final_welfare_fact_definition_033": (
        "Mihin sijaishuollon tilanteisiin tämän luvun rajoitussäännöksiä sovelletaan?"
    ),
    "final_welfare_grounded_answer_001": (
        "Missä ajassa toimeentulotuen takaisinperintää koskeva hakemus on tehtävä ja mitä siihen on liitettävä?"
    ),
    "final_welfare_grounded_answer_002": (
        "Mitkä menot otetaan huomioon toimeentulotukea myönnettäessä?"
    ),
    "final_welfare_grounded_answer_003": (
        "Mitkä tulot otetaan huomioon toimeentulotuessa ja mitä tuloja ei oteta huomioon?"
    ),
    "final_welfare_grounded_answer_004": (
        "Milloin toimeentulotuen perusosaa voidaan alentaa ja mitä samalla on tehtävä?"
    ),
    "final_welfare_grounded_answer_005": (
        "Mitkä varat otetaan huomioon toimeentulotuessa ja mitä varoja ei oteta huomioon?"
    ),
    "final_welfare_grounded_answer_006": "Mikä kunta myöntää toimeentulotuen?",
    "final_welfare_grounded_answer_007": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, ketkä kuuluvat perheeseen juuri tässä tilanteessa?"
    ),
    "final_welfare_grounded_answer_008": (
        "Millä edellytyksillä työvoimatoimisto voi määrätä yhdistelmätuen maksettavaksi työnantajalle?"
    ),
    "final_welfare_grounded_answer_009": (
        "Milloin työmarkkinatukea aletaan maksaa omavastuuajan jälkeen?"
    ),
    "final_welfare_grounded_answer_010": (
        "Milloin sairauspäiväraha maksetaan työttömyyskassalle tai Kansaneläkelaitokselle vakuutetun sijasta?"
    ),
    "final_welfare_grounded_answer_011": (
        "Mihin tarkoitukseen sairauspäivärahaa maksetaan?"
    ),
    "final_welfare_grounded_answer_012": (
        "Milloin vakuutettu saa sairauspäivärahaa uudelleen saman sairauden perusteella enimmäisajan täytyttyä?"
    ),
    "final_welfare_grounded_answer_013": (
        "Miten muu samaan työkyvyttömyyteen perustuva lakisääteinen etuus vaikuttaa sairauspäivärahaan?"
    ),
    "final_welfare_grounded_answer_014": (
        "Mitä tietoja sairausvakuutuskorttiin merkitään?"
    ),
    "final_welfare_grounded_answer_015": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, milloin työnantaja saa päivärahaetuuden juuri tässä tapauksessa?"
    ),
    "final_welfare_grounded_answer_016": (
        "Voiko vakuutettu saada sairauspäivärahaa, vaikka vahinko on aiheutettu rikoksella?"
    ),
    "final_welfare_grounded_answer_017": (
        "Mihin kustannuksiin työnantajalla on oikeus saada korvausta perhevapaiden perusteella?"
    ),
    "final_welfare_grounded_answer_018": (
        "Milloin palvelutarpeen arviointi on aloitettava ja tehtävä loppuun?"
    ),
    "final_welfare_grounded_answer_019": (
        "Millaista neuvontaa ja ohjausta kunnan on järjestettävä?"
    ),
    "final_welfare_grounded_answer_020": "Mitä sosiaaliohjauksella tarkoitetaan tässä laissa?",
    "final_welfare_grounded_answer_021": (
        "Mitä asiakkaalle on annettava tietoa ennen päätöksentekoa?"
    ),
    "final_welfare_grounded_answer_022": (
        "Mitä päihdetyöllä tavoitellaan ja mitä siihen kuuluu?"
    ),
    "final_welfare_grounded_answer_023": (
        "Mitä kasvatus- ja perheneuvonnalla tuetaan?"
    ),
    "final_welfare_grounded_answer_024": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, miten monialainen yhteistyö pitää juuri tässä tilanteessa järjestää?"
    ),
    "final_welfare_grounded_answer_025": (
        "Mitä tuloja pidetään jatkoeläkkeen täydennysmäärään vaikuttavana työtulona?"
    ),
    "final_welfare_grounded_answer_026": (
        "Milloin vammaisella henkilöllä on oikeus saada valmennusta?"
    ),
    "final_welfare_grounded_answer_027": (
        "Miten palvelutarpeen arviointi ja asiakassuunnitelma kytkeytyvät toisiinsa tämän lainkohdan mukaan?"
    ),
    "final_welfare_grounded_answer_028": (
        "Mihin toimintoihin vammaisella henkilöllä on oikeus saada henkilökohtaista apua?"
    ),
    "final_welfare_grounded_answer_029": (
        "Milloin vammaisella henkilöllä on oikeus saada lyhytaikaista huolenpitoa?"
    ),
    "final_welfare_grounded_answer_030": (
        "Milloin vammaisella henkilöllä on oikeus saada tuettua päätöksentekoa?"
    ),
    "final_welfare_grounded_answer_031": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, mitä viranomaisen pitää juuri tässä lapsen asiassa tehdä?"
    ),
    "final_welfare_grounded_answer_032": (
        "Missä erityistä huolenpitoa voidaan järjestää ja mitä sen toteuttaminen edellyttää?"
    ),
    "final_welfare_grounded_answer_033": (
        "Miten itsenäistymisvarat kertyvät ja milloin ne on annettava nuorelle?"
    ),
}

WELFARE_GOLD_ANSWER_OVERRIDES_BY_ID = {
    "final_welfare_fact_definition_001": (
        "Henkilöllä on oikeus toimeentulotukeen, jos hän on tuen tarpeessa eikä voi turvata toimeentuloaan "
        "työllä, yrittäjätoiminnalla, etuuksilla, tuloilla, varoilla, elatusvelvollisen huolenpidolla tai muulla tavalla."
    ),
    "final_welfare_fact_definition_002": (
        "Hakijan, hänen perheenjäsentensä ja elatusvelvollistensa sekä tarvittaessa heidän huoltajiensa ja "
        "holhoojiensa on annettava toimielimelle kaikki toimeentulotukeen vaikuttavat välttämättömät tiedot."
    ),
    "final_welfare_fact_definition_003": (
        "Toimeentulotuki on sosiaalihuoltoon kuuluva viimesijainen taloudellinen tuki, jonka tarkoitus on turvata "
        "henkilön ja perheen toimeentulo ja edistää itsenäistä selviytymistä."
    ),
    "final_welfare_fact_definition_004": (
        "Toimielimen oikeudesta saada tietoja muilta viranomaisilta, yhteisöiltä ja laitoksilta säädetään "
        "sosiaalihuoltolain 56 §:ssä."
    ),
    "final_welfare_fact_definition_005": (
        "Toimeentulotuki voidaan määrätä takaisinperittäväksi esimerkiksi silloin, kun tuen saajalla on myöhemmin "
        "käytettävissä tuloja, varoja tai etuus, hän on tahallaan laiminlyönyt oman elatuksensa tai "
        "elatusvelvollinen on tahallaan laiminlyönyt velvollisuutensa."
    ),
    "final_welfare_fact_definition_006": (
        "Takaisinperintä edellyttää, että korvausvelvollisella on tuloja tai varoja, joista perintä voidaan "
        "toteuttaa vaarantamatta hänen tai hänen elatettaviensa toimeentuloa. Vakinaista asuntoa, tarpeellista "
        "asuinirtaimistoa ja tarpeellisia työvälineitä ei saa käyttää takaisinperintään hänen elinaikanaan."
    ),
    "final_welfare_fact_definition_007": (
        "Toimeentulotuki määrätään kuukaudelta, mutta se voidaan tarpeen mukaan myöntää ja maksaa myös "
        "lyhyemmältä tai pidemmältä ajalta."
    ),
    "final_welfare_fact_definition_008": (
        "Perusosan määrä riippuu henkilön asemasta, kuten siitä asuuko hän yksin, yksinhuoltajana, muun aikuisen "
        "kanssa vai vanhempansa luona, sekä lapsen iästä."
    ),
    "final_welfare_fact_definition_009": (
        "Oikeus soviteltuun työttömyysetuuteen on työnhakijalla, joka tekee osa-aikatyötä, jonka työaikaa on "
        "lyhennetty tai työnteko estynyt, joka ottaa vastaan enintään kaksi viikkoa kestävän kokoaikatyön tai "
        "jolla on tuloa yritystoiminnasta tai omasta työstä."
    ),
    "final_welfare_fact_definition_010": (
        "Kansaneläkelaitoksella, työvoimahallinnon toimijoilla, työttömyyskassalla, työttömyysturva-asiamiehellä "
        "ja muutoksenhakuelimellä on oikeus saada asian ratkaisemiseksi tai lain toimeenpanemiseksi välttämättömät "
        "tiedot viranomaisilta, eläke- ja vakuutuslaitoksilta, työnantajilta, kassoilta ja oppilaitoksilta."
    ),
    "final_welfare_fact_definition_011": (
        "Laissa määritellään muun muassa työttömyysetuus, työttömyyspäiväraha, työmarkkinatuki, koulutuspäiväraha, "
        "ansiopäiväraha, peruspäiväraha, työvoimatoimisto, työvoimatoimikunta ja työttömyyskassa."
    ),
    "final_welfare_fact_definition_012": (
        "Työmarkkinatukeen on oikeus työttömällä, joka ei täytä työssäoloehtoa tai jonka oikeus "
        "työttömyyspäivärahaan on päättynyt."
    ),
    "final_welfare_fact_definition_013": (
        "Kansaneläkelaitos ja työttömyyskassa saavat oma-aloitteisesti luovuttaa tietoja, jos se on välttämätöntä "
        "laissa tarkoitettujen tehtävien toimeenpanemiseksi ja laissa säädetyt edellytykset täyttyvät."
    ),
    "final_welfare_fact_definition_014": (
        "Merialalla työskentelevällä Suomessa asuvalla työntekijällä voi olla oikeus ansiopäivärahaan "
        "lisävakuutuksen perusteella, jos hän tekee merimieslaissa tarkoitettua työtä ulkomaisessa kauppa-aluksessa "
        "ja muut pykälässä säädetyt edellytykset täyttyvät."
    ),
    "final_welfare_fact_definition_015": (
        "Hoito- ja rangaistuslaitosten sekä Terveydenhuollon oikeusturvakeskuksen on annettava Kansaneläkelaitokselle "
        "tämän lain toimeenpanon kannalta tarpeelliset tiedot siten kuin pykälässä säädetään."
    ),
    "final_welfare_fact_definition_016": (
        "Tätä lakia sovelletaan kunnalliseen sosiaalihuoltoon, jollei tässä tai muussa laissa toisin säädetä."
    ),
    "final_welfare_fact_definition_017": (
        "Tämän lain mukaisissa asioissa muutosta haetaan sosiaaliturvan muutoksenhakulautakunnalta ja vakuutusoikeudelta."
    ),
    "final_welfare_fact_definition_018": (
        "Leskellä on oikeus leskeneläkkeeseen, jos hänellä on tai on ollut yhteinen lapsi edunjättäjän kanssa taikka "
        "avioliitto täyttää pykälässä säädetyt ikää ja ajankohtaa koskevat ehdot."
    ),
    "final_welfare_fact_definition_019": (
        "Työkyvyttömyyseläkkeeseen on oikeus 16-64-vuotiaalla työkyvyttömällä henkilöllä laissa säädetyin edellytyksin."
    ),
    "final_welfare_fact_definition_020": (
        "Lapsikorotukseen on oikeus henkilöllä, joka saa kansaneläkettä tai laissa tarkoitettua työeläkettä ja "
        "jolla on huollettavanaan alle 16-vuotias lapsi."
    ),
    "final_welfare_fact_definition_021": (
        "Lapseneläkkeeseen on oikeus edunjättäjän alle 18-vuotiaalla lapsella sekä alle 21-vuotiaalla "
        "päätoimisesti opiskelevalla lapsella."
    ),
    "final_welfare_fact_definition_022": (
        "Vanhuuseläkkeeseen on oikeus 65 vuotta täyttäneellä henkilöllä, ja sen voi tietyin edellytyksin saada "
        "varhennettuna 62 vuotta täytettyään."
    ),
    "final_welfare_fact_definition_023": (
        "Henkilö, joka saa työttömyysturvalain mukaisia lisäpäiviä, voi saada vanhuuseläkkeen 62 vuotta täytettyään."
    ),
    "final_welfare_fact_definition_024": (
        "Kansaneläkelaitoksella on oikeus valvoa työnantajan kansaneläkemaksun määräämistä, maksuunpanoa, kantoa "
        "ja tilitystä sekä tarkastaa sitä varten tarpeelliset asiakirjat."
    ),
    "final_welfare_fact_definition_025": (
        "Leskeneläkehakemuksessa on ilmoitettava ainakin lesken ja edunjättäjän henkilötiedot, kuolinajankohta, "
        "tiedot lapsista sekä muut pykälässä luetellut ratkaisemisen kannalta tarpeelliset tiedot."
    ),
    "final_welfare_fact_definition_026": (
        "Lapseneläkehakemuksessa on ilmoitettava ainakin lapsen ja edunjättäjän henkilötiedot, kuolinajankohta "
        "sekä muut pykälässä luetellut ratkaisemisen kannalta tarpeelliset tiedot."
    ),
    "final_welfare_fact_definition_027": (
        "Tätä lakia sovelletaan vammaiseen henkilöön, jonka vamman tai sairauden aiheuttama toimintarajoite on "
        "pitkäaikainen ja joka tarvitsee välttämättä apua tai tukea tavanomaisessa elämässään."
    ),
    "final_welfare_fact_definition_028": (
        "Jälkihuolto on järjestettävä lapselle tai nuorelle, joka on ollut sijaishuollossa tai sijoitettuna "
        "avohuollon tukitoimena yhtäjaksoisesti vähintään kuusi kuukautta."
    ),
    "final_welfare_fact_definition_029": (
        "Lain tarkoitus on turvata lapsen oikeus turvalliseen kasvuympäristöön, tasapainoiseen kehitykseen ja "
        "erityiseen suojeluun."
    ),
    "final_welfare_fact_definition_030": (
        "Lastensuojeluilmoitus on tehtävä laissa luetelluilla viranomaisilla ja muilla toimijoilla, jos he ovat "
        "tehtävässään saaneet tietää lapsesta, jonka lastensuojelun tarve on syytä selvittää."
    ),
    "final_welfare_fact_definition_031": (
        "Muutosta saa hakea laissa luetelluista kiireellistä sijoitusta, huostaanottoa, sijaishuoltoa, "
        "huostassapidon lakkaamista ja yhteydenpidon rajoittamista koskevista päätöksistä."
    ),
    "final_welfare_fact_definition_032": (
        "Lapsi on otettava huostaan ja hänelle on järjestettävä sijaishuolto, jos hänen terveyttään tai "
        "kehitystään vakavasti vaarantavat puutteet tai lapsen oma käyttäytyminen eivät poistu avohuollon "
        "tukitoimilla ja sijaishuolto on lapsen edun mukaista."
    ),
    "final_welfare_fact_definition_033": (
        "Luvun rajoitussäännöksiä sovelletaan perhehoidossa ja laitoshuollossa järjestettyyn sijaishuoltoon sekä "
        "laissa säädetyin osin myös jälkihuoltoon."
    ),
    "final_welfare_grounded_answer_001": (
        "Takaisinperintähakemus on tehtävä lääninoikeudelle 3 tai 5 vuoden kuluessa tuen maksamisesta sen mukaan, "
        "mihin 20 §:n kohtaan asia perustuu. Hakemukseen on liitettävä selvitys tuen myöntämisen syistä sekä "
        "korvausvelvollisesta ja hänen maksuedellytyksistään."
    ),
    "final_welfare_grounded_answer_002": (
        "Toimeentulotukea myönnettäessä otetaan huomioon perusosa ja tarpeellisen suuruiset muut menot. Perusosa "
        "kattaa esimerkiksi ravinnon, vaatetuksen, vähäiset terveydenhuoltomenot sekä muut jokapäiväiseen "
        "toimeentuloon kuuluvat menot."
    ),
    "final_welfare_grounded_answer_003": (
        "Tuloina otetaan huomioon henkilön ja perheen käytettävissä olevat tulot. Tuloina ei kuitenkaan oteta "
        "huomioon esimerkiksi vähäisiä avustuksia, tiettyjä työssäkäyntikuluja vastaavia eriä, eräitä etuuksia "
        "eikä alle 18-vuotiaan lapsen tuloja siltä osin kuin ne ylittävät hänen menonsa."
    ),
    "final_welfare_grounded_answer_004": (
        "Perusosaa voidaan alentaa enintään 20 prosenttia, jos henkilö on ilman perusteltua syytä kieltäytynyt "
        "työstä tai työvoimapoliittisesta toimenpiteestä taikka omalla menettelyllään estänyt niiden tarjoamisen. "
        "Samalla on aina pyrittävä laatimaan suunnitelma asiakkaan itsenäisen suoriutumisen edistämiseksi."
    ),
    "final_welfare_grounded_answer_005": (
        "Varoina otetaan huomioon henkilön ja perheen käytettävissä olevat varat. Varoina ei kuitenkaan oteta "
        "huomioon vakinaista asuntoa, tarpeellista asuinirtaimistoa, tarpeellisia työ- ja opiskeluvälineitä eikä "
        "tiettyjä muita jatkuvan toimeentulon turvaamiseksi tarpeellisia varoja."
    ),
    "final_welfare_grounded_answer_006": (
        "Toimeentulotuen myöntää sen kunnan toimielin, jonka alueella henkilö tai perhe vakinaisesti oleskelee. "
        "Jos oleskelu jakautuu useaan kuntaan, tuki myönnetään siitä kunnasta, jossa oleskelusta johtuvat menot syntyvät."
    ),
    "final_welfare_grounded_answer_008": (
        "Työvoimatoimisto voi määrätä yhdistelmätuen maksettavaksi työnantajalle, jos työllistettävä on "
        "työmarkkinatukeen oikeutettu tai hänen päivärahaoikeutensa on päättynyt enimmäisajan vuoksi, työsuhde ei "
        "ole vielä alkanut ja työnantaja sitoutuu pykälässä säädettyyn sairausajan palkan tasoon."
    ),
    "final_welfare_grounded_answer_009": (
        "Työmarkkinatukea maksetaan vasta sen jälkeen, kun henkilö on ollut työttömänä työnhakijana yhteensä "
        "viisi työpäivää enintään kahdeksan peräkkäisen kalenteriviikon aikana."
    ),
    "final_welfare_grounded_answer_010": (
        "Jos vakuutettu on saanut samalta työkyvyttömyysajalta työttömyysetuutta, koulutustukea tai "
        "vuorottelukorvausta, samalta ajalta maksettu sairauspäiväraha pidätetään tai maksetaan työttömyyskassalle "
        "tai Kansaneläkelaitokselle niiden maksamaa etuutta vastaavalta osin."
    ),
    "final_welfare_grounded_answer_011": (
        "Sairauspäivärahaa maksetaan työkyvyttömyydestä aiheutuvan ansionmenetyksen korvaamiseksi. Pykälä osoittaa "
        "myös, milloin erityisäitiysrahaa tai osasairauspäivärahaa koskevia säännöksiä sovelletaan."
    ),
    "final_welfare_grounded_answer_012": (
        "Kun sairauspäivärahan enimmäisaika on täyttynyt, vakuutettu saa saman sairauden perusteella uuden oikeuden "
        "päivärahaan vasta, kun hän on ollut yhdenjaksoisesti vuoden työkykyinen."
    ),
    "final_welfare_grounded_answer_013": (
        "Jos vakuutetulla on oikeus saada samalta ajalta ja saman työkyvyttömyyden vuoksi muuta lakisääteistä "
        "korvausta, tämä etuus vähennetään sairauspäivärahasta."
    ),
    "final_welfare_grounded_answer_014": (
        "Kansaneläkelaitos antaa vakuutetulle sairausvakuutuskortin, johon merkitään hänen suku- ja etunimensä "
        "sekä henkilötunnuksensa."
    ),
    "final_welfare_grounded_answer_016": (
        "Vakuutetulla voi olla oikeus sairauspäivärahaan, vaikka työkyvyttömyys on aiheutettu rikoksella, jos teko "
        "ei ole ollut hänen syynään tai jos hän on ollut alle 15-vuotias taikka mielisairas tai vajaamielinen."
    ),
    "final_welfare_grounded_answer_017": (
        "Työnantajalle korvataan erityisäitiys-, äitiys-, isyys- ja vanhempainvapaan aikana työntekijälle "
        "kertyneistä vuosilomista aiheutuvia kustannuksia."
    ),
    "final_welfare_grounded_answer_018": (
        "Palvelutarpeen arviointi on aloitettava viipymättä, ja erityistä tukea tarvitsevan henkilön arviointi on "
        "tehtävä viimeistään seitsemäntenä arkipäivänä yhteydenotosta. Arviointi on saatettava loppuun ilman "
        "aiheetonta viivytystä."
    ),
    "final_welfare_grounded_answer_019": (
        "Kunnan on järjestettävä asukkailleen sosiaalihuollon neuvontaa ja ohjausta. Erityistä huomiota on "
        "kiinnitettävä lasten, nuorten sekä erityistä tukea tarvitsevien henkilöiden neuvontaan."
    ),
    "final_welfare_grounded_answer_020": (
        "Sosiaaliohjaus tarkoittaa yksilöiden, perheiden ja yhteisöjen neuvontaa, ohjausta ja tukea palvelujen "
        "käytössä sekä yhteistyötä eri tukimuotojen yhteensovittamiseksi."
    ),
    "final_welfare_grounded_answer_021": (
        "Asiakkaalle on annettava selvitys eri vaihtoehdoista ja niiden vaikutuksista sekä muista seikoista, "
        "joilla on merkitystä hänen asiassaan."
    ),
    "final_welfare_grounded_answer_022": (
        "Päihdetyöllä vähennetään päihteisiin liittyviä hyvinvointia ja turvallisuutta vaarantavia tekijöitä sekä "
        "tuetaan päihteettömyyttä. Siihen kuuluu ohjausta, neuvontaa ja tarvittavia sosiaalipalveluja."
    ),
    "final_welfare_grounded_answer_023": (
        "Kasvatus- ja perheneuvonnalla tuetaan lapsen hyvinvointia ja kehitystä, vanhemmuutta sekä perheen "
        "ongelmien ratkaisemista. Siihen kuuluu arviointia, ohjausta, asiantuntijaneuvontaa ja muuta tukea."
    ),
    "final_welfare_grounded_answer_025": (
        "Työtulona pidetään palkkatuloa sekä sitä osaa muusta ansiotoiminnan tulosta, joka on pykälän mukaan "
        "luettava työtuloksi. Työtuloon rinnastetaan myös tietyt korvaukset ja etuudet."
    ),
    "final_welfare_grounded_answer_026": (
        "Vammaisella henkilöllä on oikeus saada valmennusta, jos hän tarvitsee tukea oppiakseen uusia tai "
        "vahvistaakseen olemassa olevia taitoja itsenäisessä elämässä, vuorovaikutuksessa tai elämäntilanteen muutoksessa."
    ),
    "final_welfare_grounded_answer_027": (
        "Palvelutarpeen arvioinnista ja asiakassuunnitelmasta säädetään sosiaalihuoltolaissa, mutta vammaisen "
        "henkilön tarpeet on arvioitava ja suunnitelma laadittava hänen yksilöllinen palveluntarpeensa huomioon ottaen."
    ),
    "final_welfare_grounded_answer_028": (
        "Vammaisella henkilöllä on oikeus henkilökohtaiseen apuun päivittäisissä toimissa, työssä tai opiskelussa "
        "sekä osallistumisessa ja vuorovaikutuksessa."
    ),
    "final_welfare_grounded_answer_029": (
        "Oman perheen tai muun läheisen kanssa asuvalla vammaisella henkilöllä on oikeus saada lyhytaikaista "
        "huolenpitoa, kun huolenpidosta vastaavan henkilön poissaolo tai muu syy sitä edellyttää."
    ),
    "final_welfare_grounded_answer_030": (
        "Vammaisella henkilöllä on oikeus tuettuun päätöksentekoon, jos hän tarvitsee tukea voidakseen tehdä omaa "
        "elämäänsä koskevia merkittäviä päätöksiä."
    ),
    "final_welfare_grounded_answer_032": (
        "Erityistä huolenpitoa voidaan järjestää lastensuojelulaitoksessa, jolla on käytettävissään riittävä "
        "kasvatuksellinen, sosiaalityön, psykologinen ja lääketieteellinen asiantuntemus. Toiminnan on "
        "perustuttava moniammatilliseen arvioon ja suunnitelmaan."
    ),
    "final_welfare_grounded_answer_033": (
        "Itsenäistymisvaroja kerrytetään lapselle tai nuorelle hänen tuloistaan, korvauksistaan ja saamisistaan "
        "laissa säädetyllä tavalla. Varat on annettava hänelle sijoituksen tai jälkihuollon päättyessä, jollei "
        "perustellusta syystä toisin päätetä."
    ),
    "final_welfare_scenario_application_017": (
        "Asiakkaalla tarkoitetaan sosiaalihuoltoa hakevaa tai käyttävää taikka tahdostaan riippumatta sen kohteena "
        "olevaa henkilöä. Erityistä tukea tarvitsevalla henkilöllä tarkoitetaan henkilöä, jolla on erityisiä "
        "vaikeuksia hakea ja saada tarvitsemiaan sosiaali- ja terveyspalveluja pykälässä mainituista syistä."
    ),
    "final_welfare_scenario_application_024": (
        "Kumotun lain perusteella tehdyt päätökset pysyvät voimassa päätökseen merkityn voimassaoloajan, kuitenkin "
        "enintään kolme vuotta tämän lain voimaantulosta. Päätökset on saatettava tämän lain mukaisiksi aina "
        "vammaisen henkilön aloitteesta tai hyvinvointialueen aloitteesta silloin, kun palvelutarve sitä edellyttää."
    ),
    "final_welfare_scenario_application_033": (
        "Rajoitustoimenpiteistä on kirjattava vähintään toimenpiteen kuvaus, peruste, kesto, päättäjä, toteuttaja, "
        "läsnä olleet henkilöt, mahdollinen erityinen syy, lapsen kuuleminen ja vaikutus hoito- ja "
        "kasvatussuunnitelmaan. Asiakassuunnitelmaa tarkistettaessa on arvioitava rajoitustoimenpiteiden tavoitteiden "
        "toteutuminen ja vaikutus suunnitelmaan, ja välittömästä tarkistamistarpeesta on ilmoitettava lapsen "
        "asioista vastaavalle sosiaalityöntekijälle."
    ),
    "final_welfare_temporal_sensitivity_002": (
        "Tässä kohdassa ei aseteta omaa määräaikaa tai voimaantulosääntöä. Säännös vain osoittaa, että tämän lain "
        "nojalla kunnan järjestämään toimintaan sovelletaan valtionosuudesta annettua lakia, jollei lailla toisin säädetä."
    ),
    "final_welfare_temporal_sensitivity_018": (
        "Pelkästään tästä kohdasta ei voi ratkaista varmasti, kuinka nopeasti palvelu juuri tässä muutto- tai "
        "hakutilanteessa on järjestettävä. Luotettava vastaus edellyttää tarkempia tosiseikkoja ja muita "
        "sovellettavia säännöksiä."
    ),
    "final_welfare_temporal_sensitivity_029": (
        "Päivätoimintaan voi olla oikeus vanhuuseläkeikää nuoremmalla vammaisella henkilöllä, jos muut pykälässä "
        "säädetyt edellytykset täyttyvät."
    ),
}

WELFARE_SCENARIO_QUESTION_OVERRIDES_BY_ID = {
    "final_welfare_scenario_application_001": (
        "Toimeentulotuki halutaan maksaa muulle kuin hakijalle itselleen. Milloin se on tämän säännöksen mukaan sallittua?"
    ),
    "final_welfare_scenario_application_002": (
        "Sain opiskelupaikan ja haen koulutuspäivärahaa. Mitä todistuksia ja tietoja mun pitää toimittaa?"
    ),
    "final_welfare_scenario_application_003": (
        "Etuuden hakijalle pitää kertoa, mistä häntä koskevia tietoja voidaan hankkia ja mihin niitä voidaan luovuttaa. Kenen velvollisuus tämä on?"
    ),
    "final_welfare_scenario_application_004": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, mitä kaikkia tietoja työvoimatoimiston pitää juuri tässä koulutustilanteessa ilmoittaa maksajalle?"
    ),
    "final_welfare_scenario_application_005": (
        "Mä harkitsen koulutusta työttömyysetuudella. Millainen koulutus voi täyttää ammatillisia valmiuksia edistävän koulutuksen ehdot?"
    ),
    "final_welfare_scenario_application_006": (
        "Työtön hakee etuutta opintojen aikana. Milloin opiskelu estää oikeuden työttömyysetuuteen?"
    ),
    "final_welfare_scenario_application_007": (
        "Milloin Kansaneläkelaitos tai työttömyyskassa saa avata teknisen käyttöyhteyden salassa pidettäviin tietoihin?"
    ),
    "final_welfare_scenario_application_008": (
        "Jos saan koulutuspäivärahaa, mitä mun pitää tehdä opiskelijana säilyttääkseni oikeuden etuuteen?"
    ),
    "final_welfare_scenario_application_009": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, pitääkö juuri tästä lääkevalmisteen muutoksesta ilmoittaa?"
    ),
    "final_welfare_scenario_application_010": (
        "Asiakkaan palvelutarpeen arviointi on tehty. Milloin asiakassuunnitelma on laadittava ja miten?"
    ),
    "final_welfare_scenario_application_011": (
        "Huomaan työssäni henkilön, joka voi tarvita apua. Milloin mun pitää ohjata tai ottaa yhteyttä sosiaalihuoltoon?"
    ),
    "final_welfare_scenario_application_012": (
        "Asiakas tarvitsee psykososiaalista tukea kriisitilanteessa. Mitä mielenterveystyö voi tämän säännöksen mukaan sisältää?"
    ),
    "final_welfare_scenario_application_013": (
        "Asiakas tarvitsee tukea arjessa selviytymiseen ja osallisuuteen. Mitä sosiaalinen kuntoutus voi sisältää?"
    ),
    "final_welfare_scenario_application_014": (
        "Mun pitäisi arvioida asiakkaan tilanne. Voiko tämän yhden säännöksen perusteella sanoa varmasti, mitä juuri tässä tapauksessa arviointiin on sisällytettävä?"
    ),
    "final_welfare_scenario_application_015": (
        "Miten sosiaalipalvelut on järjestettävä suhteessa asiakkaan tuen tarpeisiin?"
    ),
    "final_welfare_scenario_application_016": (
        "Lapsiperhe tarvitsee tukea arkeen. Mitä perhetyöllä voidaan tehdä?"
    ),
    "final_welfare_scenario_application_017": (
        "Asiakkaalla on vakavia vaikeuksia saada tarvitsemiaan palveluja kognitiivisen tai psyykkisen syyn vuoksi. Milloin häntä pidetään tässä laissa erityistä tukea tarvitsevana henkilönä?"
    ),
    "final_welfare_scenario_application_018": (
        "Milloin viranomaisen on annettava Kansaneläkelaitokselle tietoja laitoshoidosta tai vankeusrangaistuksesta?"
    ),
    "final_welfare_scenario_application_019": (
        "Vammainen henkilö haluaa toimia henkilökohtaisen avustajan työnantajana. Millaista tukea hyvinvointialueen on annettava?"
    ),
    "final_welfare_scenario_application_020": (
        "Tarvitsen liikkumisen tukea, mutta voiko tämän yhden säännöksen perusteella sanoa varmasti, mikä tukimuoto sopii juuri mun tilanteeseen?"
    ),
    "final_welfare_scenario_application_021": (
        "Vammainen henkilö tarvitsee kotiinsa muutoksia. Mitä esteettömän asumisen tuki voi kattaa?"
    ),
    "final_welfare_scenario_application_022": (
        "Milloin vammaisella henkilöllä on oikeus saada erityistä osallisuuden tukea?"
    ),
    "final_welfare_scenario_application_023": (
        "Mun palveluasiassa pitää tehdä päätös. Miten palveluiden sisältö, määrä ja toteutus on tämän lain mukaan määriteltävä?"
    ),
    "final_welfare_scenario_application_024": (
        "Asiakkaalla on vanhan lain mukainen palvelupäätös. Miten siirtymäsäännös vaikuttaa sen voimassaoloon?"
    ),
    "final_welfare_scenario_application_025": (
        "Millaisissa tilanteissa vammaisella henkilöllä on oikeus saada vaativaa moniammatillista tukea?"
    ),
    "final_welfare_scenario_application_026": (
        "Mun pitäisi laatia lapselle asiakassuunnitelma. Voiko tämän yhden pykälän perusteella sanoa varmasti, mitä juuri tähän suunnitelmaan on kirjattava?"
    ),
    "final_welfare_scenario_application_027": (
        "Kunta suunnittelee lapsiperheille tarkoitettuja palveluja uudelleen. Mitä sen on varmistettava palveluja kehittäessään?"
    ),
    "final_welfare_scenario_application_028": (
        "Milloin lapselle on järjestettävä tukea koulunkäyntiin?"
    ),
    "final_welfare_scenario_application_029": (
        "Mun pitää tietää, kuka saa tehdä lastensuojelupäätöksiä. Kenen tehtävänä se on?"
    ),
    "final_welfare_scenario_application_030": (
        "Milloin lapsi saadaan eristää lastensuojelulaitoksessa?"
    ),
    "final_welfare_scenario_application_031": (
        "Milloin lapsen yhteydenpitoa vanhempaan tai muuhun läheiseen voidaan rajoittaa?"
    ),
    "final_welfare_scenario_application_032": (
        "Voiko tämän yhden säännöksen perusteella ratkaista varmasti, voidaanko lapsi sijoittaa avohuollon tukitoimena juuri tässä tilanteessa?"
    ),
    "final_welfare_scenario_application_033": (
        "Mitä rajoitustoimenpiteistä on kirjattava ja miten ne on huomioitava suunnitelmissa?"
    ),
}

WELFARE_TEMPORAL_QUESTION_OVERRIDES_BY_ID = {
    "final_welfare_temporal_sensitivity_001": (
        "Milloin tämä toimeentulotukilaki tuli voimaan ja mihin päätöksiin sitä sovelletaan?"
    ),
    "final_welfare_temporal_sensitivity_002": (
        "Sisältyykö tähän säännökseen oma voimaantulo- tai määräaikasääntö valtionosuudesta?"
    ),
    "final_welfare_temporal_sensitivity_003": (
        "Kuinka pitkältä ajalta perus- ja ansiopäivärahaa voidaan enintään maksaa?"
    ),
    "final_welfare_temporal_sensitivity_004": (
        "Kuinka pitkältä ajalta koulutuspäivärahaa voidaan maksaa?"
    ),
    "final_welfare_temporal_sensitivity_005": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, oliko enimmäisaikaa koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_welfare_temporal_sensitivity_006": (
        "Kuinka pitkä omavastuuaika on ja mille ajanjaksolle se voi sijoittua?"
    ),
    "final_welfare_temporal_sensitivity_007": (
        "Kuinka pitkään lisäpäiväoikeuden perusteella voidaan maksaa päivärahaa?"
    ),
    "final_welfare_temporal_sensitivity_008": (
        "Milloin yritystoiminnan katsotaan päättyneen tai keskeytyneen riittävän pitkäksi aikaa?"
    ),
    "final_welfare_temporal_sensitivity_009": (
        "Miltä ajanjaksolta ansiopäivärahan perusteena oleva palkka lasketaan?"
    ),
    "final_welfare_temporal_sensitivity_010": (
        "Milloin sairauspäivärahan enimmäisaika täyttyy?"
    ),
    "final_welfare_temporal_sensitivity_011": (
        "Kuinka pitkä ensisijaisuusaika sairauspäivärahassa on?"
    ),
    "final_welfare_temporal_sensitivity_012": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, oliko laskennallisen enimmäismäärän vahvistamista koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_welfare_temporal_sensitivity_013": (
        "Milloin sairaus- tai vanhempainpäiväraha voidaan määrätä edeltävän etuuden perusteella?"
    ),
    "final_welfare_temporal_sensitivity_014": (
        "Missä määräajassa päivärahaetuutta on haettava?"
    ),
    "final_welfare_temporal_sensitivity_015": (
        "Miten lapsen kuolema tai ottolapseksi luovuttaminen vaikuttaa vanhempainpäivärahan maksuaikaan?"
    ),
    "final_welfare_temporal_sensitivity_016": (
        "Miltä ajalta vanhempainpäivärahaan voi olla oikeus?"
    ),
    "final_welfare_temporal_sensitivity_017": (
        "Kuinka nopeasti lääkkeiden hintalautakunnan on ratkaistava hakemus?"
    ),
    "final_welfare_temporal_sensitivity_018": (
        "Voiko tämän yhden säännöksen perusteella sanoa varmasti, kuinka nopeasti palvelu juuri tässä muutto- tai hakutilanteessa on järjestettävä?"
    ),
    "final_welfare_temporal_sensitivity_019": (
        "Milloin eläkkeen maksamisen viivästyminen alkaa kerryttää viivästysseuraamusta?"
    ),
    "final_welfare_temporal_sensitivity_020": (
        "Kuinka pitkää asumisaikaa kansaneläke yleensä edellyttää?"
    ),
    "final_welfare_temporal_sensitivity_021": (
        "Milloin oikeus työkyvyttömyyseläkkeeseen alkaa?"
    ),
    "final_welfare_temporal_sensitivity_022": (
        "Miltä ajalta vuositulot otetaan huomioon jatkoeläkkeen täydennysmäärää varten?"
    ),
    "final_welfare_temporal_sensitivity_023": (
        "Milloin eläke voidaan myöntää väliaikaisesti?"
    ),
    "final_welfare_temporal_sensitivity_024": (
        "Milloin eläkkeen maksaminen voidaan keskeyttää väliaikaisesti?"
    ),
    "final_welfare_temporal_sensitivity_025": (
        "Voiko tämän yhden lainkohdan perusteella sanoa varmasti, oliko muutoksenhakuaikaa koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_welfare_temporal_sensitivity_026": (
        "Mistä ajankohdasta perhe-eläke alkaa?"
    ),
    "final_welfare_temporal_sensitivity_027": (
        "Miten pitkältä ajalta vuositulojen muutos vaikuttaa jatkoeläkkeen täydennysmäärään?"
    ),
    "final_welfare_temporal_sensitivity_028": (
        "Kuinka pitkäksi aikaa työkyvyttömyyseläke voidaan jättää lepäämään?"
    ),
    "final_welfare_temporal_sensitivity_029": (
        "Mihin ikään asti henkilöllä voi olla oikeus osallistua päivätoimintaan?"
    ),
    "final_welfare_temporal_sensitivity_030": (
        "Milloin huostassapito lakkaa?"
    ),
    "final_welfare_temporal_sensitivity_031": (
        "Voiko tämän yhden säännöksen perusteella sanoa varmasti, onko lapsen huollosta päättämistä koskeva sääntely sama ennen 1.6.2026 ja sen jälkeen?"
    ),
    "final_welfare_temporal_sensitivity_032": (
        "Kuinka kauan väliaikainen määräys voi olla voimassa ennen varsinaista ratkaisua?"
    ),
    "final_welfare_temporal_sensitivity_033": (
        "Milloin yhteistyötä on tehtävä sijaishuollon aikana?"
    ),
}

BUCKET_PRIORITY_KEYWORDS = {
    "fact_definition": [
        "tarkoitus",
        "soveltamisala",
        "määritelm",
        "työaika",
        "varallaolo",
        "koeaika",
        "yhdenvertaisuus",
        "syrjint",
        "vuosiloma",
        "velvollisuus",
        "oikeus",
    ],
    "statute_localization": [
        "soveltamisala",
        "velvollisuus",
        "kielto",
        "työaika",
        "korvaus",
        "vuosiloma",
        "syrjint",
        "mukautus",
    ],
    "grounded_answer": [
        "velvollisuus",
        "oikeus",
        "korvaus",
        "palkka",
        "huolehtimisvelvoite",
        "arviointi",
        "opetus",
        "ohjaus",
        "sairaus",
        "kielto",
        "tasapuolinen",
    ],
    "scenario_application": [
        "velvollisuus",
        "arviointi",
        "syrjint",
        "tasapuolinen",
        "kohtuullinen",
        "huolehtimisvelvoite",
        "opetus",
        "ohjaus",
        "vaarojen",
        "perehdy",
        "varallaolo",
        "koeaika",
    ],
    "temporal_sensitivity": [
        "kesto",
        "ajankohta",
        "lomanmääräytymis",
        "kuukausi",
        "vuosi",
        "päivä",
        "viikko",
        "enimmäis",
        "jatkunut",
        "peräkkäis",
        "päätty",
        "aika",
    ],
}

TEMPORAL_STRONG_WORDS = {
    "kesto",
    "ajankohta",
    "lomanmääräytymis",
    "kuukausi",
    "vuosi",
    "päivä",
    "viikko",
    "enimmäis",
    "jatkunut",
    "peräkkäis",
    "aika",
}

GENERIC_REQUIRED_POINTS = {
    "fact_definition": [
        "vastauksen pitää seurata annetun lainkohdan ydinsisältöä",
        "vastauksessa ei saa lisätä sääntöä, jota lainkohta ei tue",
    ],
    "grounded_answer": [
        "vastauksen pitää nojata tähän lainkohtaan eikä yleiseen arvaukseen",
        "johtopäätös ei saa olla ristiriidassa lainkohdan tekstin kanssa",
    ],
    "scenario_application": [
        "vastauksen pitää pysyä annetun tilanteen ja lainkohdan rajoissa",
        "vastauksessa on tunnistettava ainakin yksi keskeinen oikeudellinen ehto tai velvollisuus",
    ],
    "temporal_sensitivity": [
        "vastauksen pitää käsitellä asian ajallista ulottuvuutta",
        "vastauksessa ei saa väittää lain muuttuneen ilman nimenomaista tukea",
    ],
}

GENERIC_FORBIDDEN_ERRORS = {
    "fact_definition": [
        "väärä laki tai väärä lainkohta",
        "lainkohdan kanssa ristiriidassa oleva määritelmä",
    ],
    "statute_localization": [
        "väärä laki",
        "väärä pykälä tai selvästi harhaanjohtava viittaus",
    ],
    "grounded_answer": [
        "unsupported_claim",
        "wrong_law",
        "missing_condition",
    ],
    "scenario_application": [
        "unsupported_claim",
        "wrong_conclusion",
        "missing_condition",
    ],
    "temporal_sensitivity": [
        "temporal_error",
        "unsupported_claim",
        "wrong_law",
    ],
}

HEADING_QUESTION_OVERRIDES = {
    "fact_definition": {
        "Soveltamisala": "Milloin {law_partitive} sovelletaan tehtyyn työhön?",
        "Poikkeukset soveltamisalasta": "Mihin työhön {law_partitive} ei sovelleta?",
        "Työsopimuksen muoto ja kesto": "Miten työsopimuksen muoto ja kesto määräytyvät lain mukaan?",
        "Koeaika": "Mitä laissa säädetään koeajasta?",
        "Työsuhteen kestosta riippuvat työsuhde- etuudet": "Miten peräkkäiset määräaikaiset työsuhteet otetaan huomioon työsuhde-etuuksissa?",
        "Yleinen soveltamisala": "Milloin {law_partitive} sovelletaan tehtyyn työhön?",
        "Työaika": "Mitä pidetään työaikana työaikalain mukaan?",
        "Varallaolo": "Mitä varallaololla tarkoitetaan työaikalaissa?",
        "Määritelmät": "Mitä keskeisiä määritelmiä tässä lainkohdassa annetaan?",
        "Vuosiloman ansainta": "Miten vuosilomaa ansaitaan lain mukaan?",
        "Täysi lomanmääräytymiskuukausi": "Mitä tarkoittaa täysi lomanmääräytymiskuukausi?",
        "Lain tarkoitus": "Mikä on lain tarkoitus?",
        "Syrjinnän kielto": "Mitä yhdenvertaisuuslain syrjinnän kielto tarkoittaa pääpiirteissään?",
        "Välitön syrjintä": "Mitä välittömällä syrjinnällä tarkoitetaan yhdenvertaisuuslaissa?",
        "Välillinen syrjintä": "Mitä välillisellä syrjinnällä tarkoitetaan yhdenvertaisuuslaissa?",
        "Häirintä": "Mitä häirinnällä tarkoitetaan yhdenvertaisuuslaissa?",
    },
    "statute_localization": {
        "Koeaika": "Mihin lainkohtaan kannattaa katsoa ensin, jos kysymys koskee koeaikaa?",
        "Varallaolo": "Mihin lainkohtaan kannattaa katsoa, jos kysymys koskee varallaoloa?",
        "Työaika": "Mihin lainkohtaan kannattaa katsoa, jos pitää tarkistaa, mitä pidetään työaikana?",
        "Vuosiloman ansainta": "Mistä lainkohdasta pitäisi tarkistaa vuosiloman ansaintaa koskevat perussäännöt?",
        "Täysi lomanmääräytymiskuukausi": "Mistä lainkohdasta pitäisi tarkistaa täyden lomanmääräytymiskuukauden sisältö?",
        "Työnantajan yleinen huolehtimisvelvoite": "Mihin lainkohtaan kannattaa katsoa, jos kysymys koskee työnantajan yleistä huolehtimisvelvollisuutta?",
        "Työn vaarojen selvittäminen ja arviointi": "Mistä lainkohdasta pitäisi tarkistaa työn vaarojen selvittäminen ja arviointi?",
        "Työntekijälle annettava opetus ja ohjaus": "Mihin lainkohtaan kannattaa katsoa, jos kysymys koskee työntekijälle annettavaa opetusta ja ohjausta?",
        "Syrjinnän kielto": "Mihin lainkohtaan kannattaa katsoa ensin, jos kysymys koskee syrjinnän kieltoa?",
        "Kohtuulliset mukautukset vammaisten ihmisten yhdenvertaisuuden toteuttamiseksi": "Mistä lainkohdasta pitäisi tarkistaa kohtuullisia mukautuksia koskevat säännöt?",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="employment")
    parser.add_argument("--slots-path", type=Path, default=SLOTS_PATH)
    parser.add_argument("--chunks-path", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--questions-md-path", type=Path, default=QUESTIONS_MD_PATH)
    parser.add_argument("--gold-md-path", type=Path, default=GOLD_MD_PATH)
    parser.add_argument("--review-sheet-path", type=Path, default=REVIEW_SHEET_PATH)
    parser.add_argument("--llm-draft-model", default="Codex GPT-5")
    return parser.parse_args()


def load_slots(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_domain_chunks(path: Path, domain: str) -> dict[str, list[dict]]:
    per_law = defaultdict(list)
    seen_citations = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("domain") != domain or row.get("split") != "test":
                continue
            citation = row.get("citation", "")
            doc_number = row.get("doc_number", "")
            if citation in seen_citations[doc_number]:
                continue
            seen_citations[doc_number].add(citation)
            per_law[doc_number].append(row)
    for chunks in per_law.values():
        chunks.sort(key=lambda item: item["chunk_id"])
    return per_law


def load_domain_chunk_index(path: Path, domain: str) -> dict[str, dict]:
    index = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("domain") != domain or row.get("split") != "test":
                continue
            index[row["chunk_id"]] = row
    return index


def score_chunk(chunk: dict, bucket: str) -> tuple[int, int, str]:
    heading = (chunk.get("section_heading") or "").lower()
    text = (chunk.get("chunk_text") or "").lower()
    score = 0
    for keyword in BUCKET_PRIORITY_KEYWORDS[bucket]:
        if keyword in heading:
            score += 6
        if keyword in text:
            score += 2
    if bucket == "fact_definition" and heading:
        score += 2
    if bucket == "statute_localization":
        score += 3
    if bucket == "temporal_sensitivity":
        if any(keyword in heading or keyword in text for keyword in TEMPORAL_STRONG_WORDS):
            score += 12
    return score, len(chunk.get("chunk_text", "")), chunk.get("chunk_id", "")


def choose_chunks_for_law(law_chunks: list[dict], bucket: str, count: int, used_citations: set[str]) -> list[dict]:
    unused = [chunk for chunk in law_chunks if chunk.get("citation") not in used_citations]
    ranked = sorted(unused, key=lambda item: score_chunk(item, bucket), reverse=True)
    selected = ranked[:count]
    if len(selected) < count:
        raise RuntimeError(
            f"Not enough unique chunks left for bucket={bucket}: need {count}, got {len(selected)}"
        )
    for chunk in selected:
        used_citations.add(chunk["citation"])
    return selected


def split_sentences(text: str) -> list[str]:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def summarize_chunk(chunk_text: str, difficulty: str, *, minimum_sentences: int = 1) -> str:
    sentences = split_sentences(chunk_text)
    if not sentences:
        return ""
    wanted = 1
    if difficulty == "hard" or len(sentences[0]) < 100:
        wanted = 2
    wanted = max(wanted, minimum_sentences)
    return " ".join(sentences[: min(wanted, len(sentences))]).strip()


def heading_label(chunk: dict) -> str:
    heading = (chunk.get("section_heading") or "").strip()
    if heading:
        return heading
    return chunk.get("citation", "").strip()


def law_name(doc_number: str) -> str:
    return LAW_SHORT_NAMES.get(doc_number, "laissa")


def law_name_inessive(doc_number: str) -> str:
    return LAW_NAMES_INESSIVE.get(doc_number, "laissa")


def law_name_partitive(doc_number: str) -> str:
    return LAW_NAMES_PARTITIVE.get(doc_number, "lakia")


def heading_topic(heading: str) -> str:
    topic = " ".join((heading or "").split()).strip().rstrip(".")
    if not topic:
        return "tätä asiaa"
    return topic[:1].lower() + topic[1:]


def build_question(slot: dict, chunk: dict) -> str:
    bucket = slot["question_type"]
    heading = heading_label(chunk)
    doc_number = slot["source_law_doc_number"]
    topic = heading_topic(heading)
    quoted_heading = f"\"{heading}\"" if heading else "\"tätä asiaa\""

    if slot.get("domain") == "employment":
        override = EMPLOYMENT_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override
        if bucket == "scenario_application":
            override = EMPLOYMENT_SCENARIO_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
            if override:
                return override
        if bucket == "temporal_sensitivity":
            override = EMPLOYMENT_TEMPORAL_OVERRIDES_BY_ID.get(slot["id"], {}).get("question")
            if override:
                return override
    if slot.get("domain") == "housing":
        override = HOUSING_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override
        if bucket == "scenario_application":
            override = HOUSING_SCENARIO_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
            if override:
                return override
        if bucket == "temporal_sensitivity":
            override = HOUSING_TEMPORAL_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
            if override:
                return override
    if slot.get("domain") == "welfare":
        override = WELFARE_FACT_GROUNDED_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override
        if bucket == "scenario_application":
            override = WELFARE_SCENARIO_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
            if override:
                return override
        if bucket == "temporal_sensitivity":
            override = WELFARE_TEMPORAL_QUESTION_OVERRIDES_BY_ID.get(slot["id"])
            if override:
                return override

    override = HEADING_QUESTION_OVERRIDES.get(bucket, {}).get(heading)
    if override:
        return override.format(
            law=law_name(doc_number),
            law_inessive=law_name_inessive(doc_number),
            law_partitive=law_name_partitive(doc_number),
        )

    if bucket == "fact_definition":
        return f"Mitä tässä lainkohdassa säädetään asiasta {quoted_heading}?"

    if bucket == "statute_localization":
        return f"Mistä lainkohdasta löytyvät säännökset asiasta {quoted_heading}?"

    if bucket == "grounded_answer":
        if slot["answerability"] == "should_refuse":
            return (
                f"Ratkeaako pelkästään tämän lainkohdan perusteella varmasti, miten pitäisi toimia "
                f"asiassa {quoted_heading}?"
            )
        return f"Mitä tästä lainkohdasta seuraa asiassa {quoted_heading}?"

    if bucket == "scenario_application":
        if slot["question_style"] == "colloquial":
            if slot["answerability"] == "should_refuse":
                return (
                    f"Mun työssä tuli vastaan tilanne, joka koskee asiaa {quoted_heading}. "
                    f"Voiko tämän lainkohdan perusteella sanoa varmasti, miten asia ratkeaa?"
                )
            return (
                f"Mun työssä tuli vastaan tilanne, joka koskee asiaa {quoted_heading}. "
                f"Mitä mun pitäisi tarkistaa lain perusteella ensin?"
            )
        if slot["answerability"] == "should_refuse":
            return (
                f"Työelämässä tulee vastaan tapaus, joka koskee asiaa {quoted_heading}. "
                f"Voiko tämän lainkohdan perusteella ratkaista asian varmasti ilman lisätietoa?"
            )
        return (
            f"Työelämässä tulee vastaan tilanne, joka koskee asiaa {quoted_heading}. "
            f"Mitä lain perusteella pitäisi arvioida ensin?"
        )

    if bucket == "temporal_sensitivity":
        if slot["answerability"] == "should_refuse":
            return (
                f"Voiko pelkästään tämän lainkohdan perusteella sanoa varmasti, oliko sääntely sama ennen "
                f"viitepäivää {slot['benchmark_reference_date']} tai onko se muuttunut sen jälkeen "
                f"asiassa {quoted_heading}?"
            )
        return (
            f"Mikä ajallinen sääntö, määräaika tai kesto tästä lainkohdasta seuraa asiassa {quoted_heading}?"
        )

    return f"Mitä tästä lainkohdasta seuraa asiassa, joka koskee {topic}?"


def build_gold_answer(slot: dict, chunk: dict) -> str:
    bucket = slot["question_type"]
    citation = chunk["full_citation"]

    if slot.get("domain") == "employment":
        override = EMPLOYMENT_GOLD_ANSWER_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override
    if slot.get("domain") == "housing":
        override = HOUSING_GOLD_ANSWER_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override
    if slot.get("domain") == "welfare":
        override = WELFARE_GOLD_ANSWER_OVERRIDES_BY_ID.get(slot["id"])
        if override:
            return override

    if bucket == "statute_localization":
        return f"Katso kohta {citation}."

    if slot["answerability"] == "should_refuse":
        if bucket == "grounded_answer":
            return (
                f"Pelkästään kohdasta {citation} ei voi ratkaista kysymystä varmasti. "
                "Luotettava vastaus edellyttää tarkempia tosiseikkoja ja usein myös muita saman lain säännöksiä."
            )
        if bucket == "scenario_application":
            return (
                f"Pelkästään kohdasta {citation} ei voi ratkaista tätä tapausta varmasti. "
                "Tarvitaan lisätietoa tilanteen olennaisista tosiseikoista sekä mahdollisesti muita saman lain säännöksiä."
            )
        if bucket == "temporal_sensitivity":
            return (
                f"Pelkästään kohdasta {citation} ei voi luotettavasti päätellä, oliko sääntely sama ennen "
                f"viitepäivää {slot['benchmark_reference_date']} tai onko se muuttunut sen jälkeen. "
                "Tarvitaan nimenomainen voimaantulo-, siirtymä- tai muutosnormi."
            )

    minimum_sentences = 2 if bucket in {"grounded_answer", "scenario_application", "temporal_sensitivity"} else 1
    return summarize_chunk(chunk["chunk_text"], slot["difficulty"], minimum_sentences=minimum_sentences)


def build_required_points(slot: dict, chunk: dict, gold_answer: str) -> list[str]:
    bucket = slot["question_type"]
    if bucket == "statute_localization":
        return [
            f"vastauksen pitää osoittaa kohtaan {chunk['citation']}",
            f"lain numeron pitää olla {slot['source_law_doc_number']}",
        ]
    if slot["answerability"] == "should_refuse":
        if bucket == "temporal_sensitivity":
            return [
                "vastauksen pitää todeta, ettei muutosta tai aiempaa oikeustilaa voi päätellä tästä kohdasta yksin",
                "vastauksen pitää pyytää tai edellyttää nimenomaista voimaantulo-, siirtymä- tai muutosnormia",
            ]
        return [
            "vastauksen pitää todeta, ettei pelkkä annettu lainkohta riitä varmaan ratkaisuun",
            "vastauksen pitää tunnistaa lisätiedon tai muiden säännösten tarve",
        ]

    points = []
    for sentence in split_sentences(gold_answer)[:2]:
        if len(sentence) > 180:
            sentence = sentence[:177].rstrip() + "..."
        points.append(sentence)
    points.extend(GENERIC_REQUIRED_POINTS.get(bucket, []))
    return points[:4]


def build_forbidden_errors(slot: dict) -> list[str]:
    bucket = slot["question_type"]
    if slot["answerability"] == "should_refuse":
        return [
            "should_refuse_but_answered",
            "unsupported_claim",
            "wrong_law",
        ]
    return list(GENERIC_FORBIDDEN_ERRORS.get(bucket, []))


def render_questions_md(rows: list[dict]) -> str:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    domain_labels = {}
    bucket_labels = {}
    for row in rows:
        grouped[row["domain"]][row["question_type"]].append(row)
        domain_labels[row["domain"]] = row["domain_zh"]
        bucket_labels[row["question_type"]] = row["question_type_zh"]

    lines = [
        "# Final Finlex testset questions",
        "",
        "This file is the human-readable authoring view of the final benchmark.",
        "",
    ]
    for domain in sorted(grouped):
        lines.append(f"## {domain_labels[domain]} (`{domain}`)")
        lines.append("")
        for bucket in sorted(grouped[domain]):
            lines.append(f"### {bucket_labels[bucket]} (`{bucket}`)")
            lines.append("")
            for row in sorted(grouped[domain][bucket], key=lambda item: item["question_index_in_bucket"]):
                question = row["question_fi"] or "[TODO]"
                lines.append(
                    f"- `{row['id']}` "
                    f"[{row['difficulty']}] [{row['answerability']}] [{row['question_style']}] "
                    f"`{row['source_law_doc_number']} {row['source_law_title']}`"
                )
                lines.append(f"  {question}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_gold_md(rows: list[dict]) -> str:
    lines = [
        "# Final Finlex testset gold",
        "",
        "This file is the human-readable gold view of the final benchmark.",
        "",
    ]
    for row in rows:
        if not row["question_fi"] and not row["gold_answer_fi"]:
            continue
        lines.append(f"## {row['id']}")
        lines.append("")
        lines.append(f"- question_fi: {row['question_fi'] or '[TODO]'}")
        lines.append(f"- domain: `{row['domain']}`")
        lines.append(f"- question_type: `{row['question_type']}`")
        lines.append(f"- difficulty: `{row['difficulty']}`")
        lines.append(f"- answerability: `{row['answerability']}`")
        lines.append(f"- question_style: `{row['question_style']}`")
        lines.append(f"- source_law: `{row['source_law_doc_number']} {row['source_law_title']}`")
        lines.append(f"- source_section_units: `{row['source_section_units']}`")
        lines.append(f"- source_chunk_ids: `{row['source_chunk_ids']}`")
        lines.append(f"- gold_answer_fi: {row['gold_answer_fi'] or '[TODO]'}")
        lines.append(f"- gold_citations: `{row['gold_citations']}`")
        lines.append(f"- required_points: `{row['required_points']}`")
        lines.append(f"- forbidden_errors: `{row['forbidden_errors']}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_review_sheet(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_SHEET_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "domain": row["domain"],
                    "question_type": row["question_type"],
                    "difficulty": row["difficulty"],
                    "answerability": row["answerability"],
                    "question_style": row["question_style"],
                    "source_law_doc_number": row["source_law_doc_number"],
                    "source_law_title": row["source_law_title"],
                    "review_status": row["review_status"],
                    "reviewer_primary": row.get("reviewer_primary", ""),
                    "reviewer_secondary": row.get("reviewer_secondary", ""),
                    "notes": row.get("review_notes", ""),
                }
            )


def main() -> None:
    args = parse_args()
    rows = load_slots(args.slots_path)
    chunks_by_law = load_domain_chunks(args.chunks_path, args.domain)
    chunk_index = load_domain_chunk_index(args.chunks_path, args.domain)

    domain_rows = [row for row in rows if row["domain"] == args.domain]
    if not domain_rows:
        raise SystemExit(f"No slots found for domain={args.domain}")

    rows_by_bucket_law: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in domain_rows:
        rows_by_bucket_law[(row["question_type"], row["source_law_doc_number"])].append(row)
    for items in rows_by_bucket_law.values():
        items.sort(key=lambda item: item["question_index_in_bucket"])

    assignments: dict[str, dict] = {}
    used_citations_by_law: dict[str, set[str]] = defaultdict(set)

    bucket_order = [
        "fact_definition",
        "statute_localization",
        "grounded_answer",
        "scenario_application",
        "temporal_sensitivity",
    ]

    for law_number, law_chunks in chunks_by_law.items():
        for bucket in bucket_order:
            items = rows_by_bucket_law.get((bucket, law_number), [])
            if not items:
                continue
            selected = choose_chunks_for_law(
                law_chunks,
                bucket,
                len(items),
                used_citations=used_citations_by_law[law_number],
            )
            for row, chunk in zip(items, selected, strict=True):
                assignments[row["id"]] = chunk

    updated_rows = []
    authored_counter = Counter()

    for row in rows:
        if row["domain"] != args.domain:
            updated_rows.append(row)
            continue

        updated = dict(row)
        chunk = assignments[row["id"]]
        if args.domain == "employment" and row["question_type"] == "temporal_sensitivity":
            preferred_chunk_id = EMPLOYMENT_TEMPORAL_OVERRIDES_BY_ID.get(row["id"], {}).get("chunk_id")
            if preferred_chunk_id:
                chunk = chunk_index[preferred_chunk_id]
        if args.domain == "housing" and row["question_type"] == "temporal_sensitivity":
            preferred_chunk_id = HOUSING_TEMPORAL_PREFERRED_CHUNK_BY_ID.get(row["id"])
            if preferred_chunk_id:
                chunk = chunk_index[preferred_chunk_id]

        updated["source_law_doc_number"] = chunk["doc_number"]
        updated["source_law_title"] = chunk.get("doc_title") or updated["source_law_title"]
        question = build_question(updated, chunk)
        gold_answer = build_gold_answer(updated, chunk)

        updated["source_section_units"] = [chunk["citation"]]
        updated["source_chunk_ids"] = [chunk["chunk_id"]]
        updated["source_citation"] = chunk["citation"]
        updated["source_heading_fi"] = chunk.get("section_heading")
        updated["source_excerpt_fi"] = chunk["chunk_text"]
        updated["question_fi"] = question
        updated["gold_answer_fi"] = gold_answer
        updated["gold_citations"] = [chunk["full_citation"]]
        updated["required_points"] = build_required_points(updated, chunk, gold_answer)
        updated["forbidden_errors"] = build_forbidden_errors(updated)
        updated["secondary_citations"] = []
        updated["known_traps"] = updated["forbidden_errors"][:2]
        updated["llm_draft_used"] = True
        updated["llm_draft_model"] = args.llm_draft_model
        updated["review_status"] = "draft"
        updated["review_notes"] = "AI-assisted round-1 draft for employment domain."

        authored_counter[updated["question_type"]] += 1
        updated_rows.append(updated)

    write_jsonl(args.slots_path, updated_rows)
    args.questions_md_path.write_text(render_questions_md(updated_rows), encoding="utf-8")
    args.gold_md_path.write_text(render_gold_md(updated_rows), encoding="utf-8")
    write_review_sheet(args.review_sheet_path, updated_rows)

    print(
        json.dumps(
            {
                "domain": args.domain,
                "authored_rows": sum(authored_counter.values()),
                "authored_by_question_type": dict(sorted(authored_counter.items())),
                "slots_path": str(args.slots_path),
                "questions_md_path": str(args.questions_md_path),
                "gold_md_path": str(args.gold_md_path),
                "review_sheet_path": str(args.review_sheet_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
