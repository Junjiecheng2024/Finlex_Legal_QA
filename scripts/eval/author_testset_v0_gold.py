#!/usr/bin/env python3
"""Fill gold answers and citations for the Finlex testset v0 slots."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SLOTS_PATH = REPO_ROOT / "data_processed" / "testset" / "testset_v0_slots.jsonl"
GOLD_MD_PATH = REPO_ROOT / "data_processed" / "testset" / "testset_v0_gold.md"


CIT = {
    "TSL_1_1": "55/2001 Työsopimuslaki, 1 luku 1 § Soveltamisala",
    "TSL_1_1_1": "55/2001 Työsopimuslaki, 1 luku 1 § 1 mom. Soveltamisala",
    "TSL_1_1_2": "55/2001 Työsopimuslaki, 1 luku 1 § 2 mom. Soveltamisala",
    "TSL_1_3": "55/2001 Työsopimuslaki, 1 luku 3 § Työsopimuksen muoto ja kesto",
    "TSL_1_3_1": "55/2001 Työsopimuslaki, 1 luku 3 § 1 mom. Työsopimuksen muoto ja kesto",
    "TSL_1_3_2": "55/2001 Työsopimuslaki, 1 luku 3 § 2 mom. Työsopimuksen muoto ja kesto",
    "TSL_1_4": "55/2001 Työsopimuslaki, 1 luku 4 § Koeaika",
    "TSL_1_4_1": "55/2001 Työsopimuslaki, 1 luku 4 § 1 mom. Koeaika",
    "TSL_1_4_2": "55/2001 Työsopimuslaki, 1 luku 4 § 2 mom. Koeaika",
    "TSL_1_4_4": "55/2001 Työsopimuslaki, 1 luku 4 § 4 mom. Koeaika",
    "TSL_1_5": "55/2001 Työsopimuslaki, 1 luku 5 § Työsuhteen kestosta riippuvat työsuhde-etuudet",
    "TSL_1_5_1": "55/2001 Työsopimuslaki, 1 luku 5 § 1 mom. Työsuhteen kestosta riippuvat työsuhde-etuudet",
    "TSL_2_2": "55/2001 Työsopimuslaki, 2 luku 2 § Syrjintäkielto ja tasapuolinen kohtelu",
    "TAL_2_3": "872/2019 Työaikalaki, 2 luku 3 § Työaika",
    "TAL_2_4": "872/2019 Työaikalaki, 2 luku 4 § Varallaolo",
    "TAL_2_4_1": "872/2019 Työaikalaki, 2 luku 4 § 1 mom. Varallaolo",
    "TAL_2_4_2": "872/2019 Työaikalaki, 2 luku 4 § 2 mom. Varallaolo",
    "TAL_5_16": "872/2019 Työaikalaki, 5 luku 16 § Lisä- ja ylityö",
    "TAL_5_16_1": "872/2019 Työaikalaki, 5 luku 16 § 1 mom. Lisä- ja ylityö",
    "TAL_6_24": "872/2019 Työaikalaki, 6 luku 24 § Päivittäiset tauot",
    "TAL_6_24_1": "872/2019 Työaikalaki, 6 luku 24 § 1 mom. Päivittäiset tauot",
    "TAL_6_25": "872/2019 Työaikalaki, 6 luku 25 § Vuorokausilepo",
    "TAL_6_25_1": "872/2019 Työaikalaki, 6 luku 25 § 1 mom. Vuorokausilepo",
    "TAL_6_27": "872/2019 Työaikalaki, 6 luku 27 § Viikkolepo",
    "TAL_6_27_1": "872/2019 Työaikalaki, 6 luku 27 § 1 mom. Viikkolepo",
    "VLL_2_5": "162/2005 Vuosilomalaki, 2 luku 5 § Vuosiloman ansainta",
    "VLL_2_5_1": "162/2005 Vuosilomalaki, 2 luku 5 § 1 mom. Vuosiloman ansainta",
    "VLL_2_6": "162/2005 Vuosilomalaki, 2 luku 6 § Täysi lomanmääräytymiskuukausi",
    "VLL_2_6_1": "162/2005 Vuosilomalaki, 2 luku 6 § 1 mom. Täysi lomanmääräytymiskuukausi",
    "VLL_2_6_2": "162/2005 Vuosilomalaki, 2 luku 6 § 2 mom. Täysi lomanmääräytymiskuukausi",
    "VLL_2_7": "162/2005 Vuosilomalaki, 2 luku 7 § Työssäolon veroinen aika",
    "VLL_2_7_4": "162/2005 Vuosilomalaki, 2 luku 7 § 4 mom. Työssäolon veroinen aika",
    "VLL_1_4": "162/2005 Vuosilomalaki, 1 luku 4 § Määritelmät",
    "VLL_5_25": "162/2005 Vuosilomalaki, 5 luku 25 § Työkyvyttömyys vuosiloman alkaessa ja aikana",
    "TTL_1_1": "738/2002 Työturvallisuuslaki, 1 luku 1 § Tarkoitus",
    "TTL_1_3": "738/2002 Työturvallisuuslaki, 1 luku 3 § Lain soveltaminen vuokratyössä",
    "TTL_1_3_1": "738/2002 Työturvallisuuslaki, 1 luku 3 § 1 mom. Lain soveltaminen vuokratyössä",
    "TTL_1_3_3": "738/2002 Työturvallisuuslaki, 1 luku 3 § 3 mom. Lain soveltaminen vuokratyössä",
    "TTL_2_8": "738/2002 Työturvallisuuslaki, 2 luku 8 § Työnantajan yleinen huolehtimisvelvoite",
    "TTL_2_8_1": "738/2002 Työturvallisuuslaki, 2 luku 8 § 1 mom. Työnantajan yleinen huolehtimisvelvoite",
    "TTL_2_10": "738/2002 Työturvallisuuslaki, 2 luku 10 § Työn vaarojen selvittäminen ja arviointi",
    "TTL_2_10_1": "738/2002 Työturvallisuuslaki, 2 luku 10 § 1 mom. Työn vaarojen selvittäminen ja arviointi",
    "TTL_2_10_8": "738/2002 Työturvallisuuslaki, 2 luku 10 § 8 mom. Työn vaarojen selvittäminen ja arviointi",
    "TTL_2_14": "738/2002 Työturvallisuuslaki, 2 luku 14 § Työntekijälle annettava opetus ja ohjaus",
    "YVL_2_7": "1325/2014 Yhdenvertaisuuslaki, 2 luku 7 § Työnantajan velvollisuus edistää yhdenvertaisuutta",
    "YVL_3_8": "1325/2014 Yhdenvertaisuuslaki, 3 luku 8 § Syrjinnän kielto",
    "YVL_3_10": "1325/2014 Yhdenvertaisuuslaki, 3 luku 10 § Välitön syrjintä",
    "YVL_3_13": "1325/2014 Yhdenvertaisuuslaki, 3 luku 13 § Välillinen syrjintä",
    "YVL_3_14": "1325/2014 Yhdenvertaisuuslaki, 3 luku 14 § Häirintä",
    "YVL_3_17": "1325/2014 Yhdenvertaisuuslaki, 3 luku 17 § Syrjivän työpaikkailmoittelun kielto",
    "AHVL_1_1": "481/1995 Laki asuinhuoneiston vuokrauksesta, 1 luku 1 § Soveltamisala",
    "AHVL_1_4": "481/1995 Laki asuinhuoneiston vuokrauksesta, 1 luku 4 § Vuokrasopimuksen kesto",
    "AHVL_1_4_1": "481/1995 Laki asuinhuoneiston vuokrauksesta, 1 luku 4 § 1 mom. Vuokrasopimuksen kesto",
    "AHVL_1_5": "481/1995 Laki asuinhuoneiston vuokrauksesta, 1 luku 5 § Vuokrasopimuksen muoto ja sen vaikutus vuokrasuhteen kestoon",
    "AHVL_1_5_1": "481/1995 Laki asuinhuoneiston vuokrauksesta, 1 luku 5 § 1 mom. Vuokrasopimuksen muoto ja sen vaikutus vuokrasuhteen kestoon",
    "AHVL_2_17": "481/1995 Laki asuinhuoneiston vuokrauksesta, 2 luku 17 § Asuinhuoneiston luovuttaminen toisen käytettäväksi",
    "AHVL_2_20": "481/1995 Laki asuinhuoneiston vuokrauksesta, 2 luku 20 § Asuinhuoneiston kunto ja sen puutteellisuus",
    "AOYL_1_3": "1599/2009 Asunto-osakeyhtiölaki, 1 luku 3 § Osakehuoneisto",
    "AOYL_1_4": "1599/2009 Asunto-osakeyhtiölaki, 1 luku 4 § Osakehuoneiston luovuttaminen toisen käyttöön",
    "AOYL_1_10": "1599/2009 Asunto-osakeyhtiölaki, 1 luku 10 § Osakkeenomistajien yhdenvertaisuus",
    "AOYL_4_1": "1599/2009 Asunto-osakeyhtiölaki, 4 luku 1 § Kunnossapitovastuun jako ja kunnossapito-oikeus",
    "AKL_1_1": "843/1994 Asuntokauppalaki, 1 luku 1 § Lain soveltamisala",
    "AKL_1_2": "843/1994 Asuntokauppalaki, 1 luku 2 § Määritelmiä",
    "AKL_1_2_4": "843/1994 Asuntokauppalaki, 1 luku 2 § 4 mom. Määritelmiä",
    "AKL_4_1": "843/1994 Asuntokauppalaki, 4 luku 1 § Luvun soveltamisala",
    "AKL_4_1_1": "843/1994 Asuntokauppalaki, 4 luku 1 § 1 mom. Luvun soveltamisala",
    "AKL_4_1_2": "843/1994 Asuntokauppalaki, 4 luku 1 § 2 mom. Luvun soveltamisala",
    "AKL_4_14": "843/1994 Asuntokauppalaki, 4 luku 14 § Yleinen virhesäännös",
    "AKL_4_15": "843/1994 Asuntokauppalaki, 4 luku 15 § Asuntoa koskevat tiedot",
    "AKL_4_17": "843/1994 Asuntokauppalaki, 4 luku 17 § Virheellisyyden määräävä ajankohta ja takuun merkitys",
    "AKL_6_1": "843/1994 Asuntokauppalaki, 6 luku 1 § Luvun soveltamisala",
    "ASO_1_1": "393/2021 Laki asumisoikeusasunnoista, 1 luku 1 § Asumisoikeus",
    "ASO_1_7": "393/2021 Laki asumisoikeusasunnoista, 1 luku 7 § Asumisoikeussopimus",
    "ASO_2_11": "393/2021 Laki asumisoikeusasunnoista, 2 luku 11 § Asukasvalinnan yleiset periaatteet",
    "ASO_2_12": "393/2021 Laki asumisoikeusasunnoista, 2 luku 12 § Asumisoikeuden haltijaa koskevat vaatimukset",
    "ASO_4_32": "393/2021 Laki asumisoikeusasunnoista, 4 luku 32 § Käyttövastike",
    "ASP_2_3": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 3 § Asuntosäästämisen aloittaminen ja asuntosäästötalletukset",
    "ASP_2_3_1": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 3 § 1 mom. Asuntosäästämisen aloittaminen ja asuntosäästötalletukset",
    "ASP_2_3_2": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 3 § 2 mom. Asuntosäästämisen aloittaminen ja asuntosäästötalletukset",
    "ASP_2_4": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 4 § Asuntosäästäjä",
    "ASP_2_4_1": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 4 § 1 mom. Asuntosäästäjä",
    "ASP_2_4_2": "339/2025 Laki asuntosäästöjärjestelmästä, 2 luku 4 § 2 mom. Asuntosäästäjä",
    "ASP_3_12": "339/2025 Laki asuntosäästöjärjestelmästä, 3 luku 12 § Omarahoitusosuus ja vastaantulolainan suuruus",
    "ASP_4_25": "339/2025 Laki asuntosäästöjärjestelmästä, 4 luku 25 § Valtiontakaus",
    "ASP_6_43": "339/2025 Laki asuntosäästöjärjestelmästä, 6 luku 43 § Voimaantulo",
    "ASP_6_43_1": "339/2025 Laki asuntosäästöjärjestelmästä, 6 luku 43 § 1 mom. Voimaantulo",
    "VTG_1": "340/2025 Laki asuntolainan valtiontakauksesta, 1 § Soveltamisala",
    "VTG_2": "340/2025 Laki asuntolainan valtiontakauksesta, 2 § Määritelmät",
    "VTG_2_4": "340/2025 Laki asuntolainan valtiontakauksesta, 2 § 4 mom. Määritelmät",
    "VTG_2_5": "340/2025 Laki asuntolainan valtiontakauksesta, 2 § 5 mom. Määritelmät",
    "VTG_3": "340/2025 Laki asuntolainan valtiontakauksesta, 3 § Valtiontakaus",
    "VTG_3_1": "340/2025 Laki asuntolainan valtiontakauksesta, 3 § 1 mom. Valtiontakaus",
    "VTG_4": "340/2025 Laki asuntolainan valtiontakauksesta, 4 § Asuntolainan ensisijainen vakuus",
    "VTG_4_1": "340/2025 Laki asuntolainan valtiontakauksesta, 4 § 1 mom. Asuntolainan ensisijainen vakuus",
    "VTG_22": "340/2025 Laki asuntolainan valtiontakauksesta, 22 § Voimaantulo",
    "VTG_22_1": "340/2025 Laki asuntolainan valtiontakauksesta, 22 § 1 mom. Voimaantulo",
    "TOT_1_1": "1412/1997 Laki toimeentulotuesta, 1 luku 1 § Toimeentulotuen tarkoitus",
    "TOT_1_2": "1412/1997 Laki toimeentulotuesta, 1 luku 2 § Oikeus toimeentulotukeen",
    "TOT_1_2_1": "1412/1997 Laki toimeentulotuesta, 1 luku 2 § 1 mom. Oikeus toimeentulotukeen",
    "TOT_1_3": "1412/1997 Laki toimeentulotuesta, 1 luku 3 § Perhe",
    "TTLAW_1_2": "1290/2002 Työttömyysturvalaki, I osa, 1 luku 2 § Etuudet",
    "TTLAW_1_2_1": "1290/2002 Työttömyysturvalaki, I osa, 1 luku 2 § 1 mom. Etuudet",
    "TTLAW_1_2_2": "1290/2002 Työttömyysturvalaki, I osa, 1 luku 2 § 2 mom. Etuudet",
    "TTLAW_1_3": "1290/2002 Työttömyysturvalaki, I osa, 1 luku 3 § Etuuden saajan yleiset oikeudet ja velvollisuudet",
    "TTLAW_1_3_2": "1290/2002 Työttömyysturvalaki, I osa, 1 luku 3 § 2 mom. Etuuden saajan yleiset oikeudet ja velvollisuudet",
    "TTLAW_2_18": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 18 § Työnhakusuunnitelmasta tai työvoimapoliittisesta toimenpiteestä kieltäytyminen",
    "TTLAW_2_18_1": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 18 § 1 mom. Työnhakusuunnitelmasta tai työvoimapoliittisesta toimenpiteestä kieltäytyminen",
    "TTLAW_2_18_2": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 18 § 2 mom. Työnhakusuunnitelmasta tai työvoimapoliittisesta toimenpiteestä kieltäytyminen",
    "TTLAW_2_18_3": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 18 § 3 mom. Työnhakusuunnitelmasta tai työvoimapoliittisesta toimenpiteestä kieltäytyminen",
    "TTLAW_2_20": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 20 § Työnhakusuunnitelman toteuttaminen",
    "TTLAW_2_20_1": "1290/2002 Työttömyysturvalaki, I osa, 2 luku 20 § 1 mom. Työnhakusuunnitelman toteuttaminen",
    "TTLAW_5_2": "1290/2002 Työttömyysturvalaki, II osa, 5 luku 2 § Palkansaajan oikeus työttömyyspäivärahaan",
    "SVL_1_1": "1224/2004 Sairausvakuutuslaki, I osa, 1 luku 1 § Lain tarkoitus",
    "SVL_2_1": "1224/2004 Sairausvakuutuslaki, II osa, 2 luku 1 § Sairaanhoitokorvaukset",
    "SVL_2_2": "1224/2004 Sairausvakuutuslaki, II osa, 2 luku 2 § Korvattavuuden yleinen periaate",
    "SVL_7_5": "1224/2004 Sairausvakuutuslaki, III osa, 7 luku 5 § Päivärahaetuuspäivät",
    "SVL_8_1": "1224/2004 Sairausvakuutuslaki, III osa, 8 luku 1 § Sairauspäiväraha",
    "SVL_8_1_1": "1224/2004 Sairausvakuutuslaki, III osa, 8 luku 1 § 1 mom. Sairauspäiväraha",
    "SVL_8_4": "1224/2004 Sairausvakuutuslaki, III osa, 8 luku 4 § Työkyvyttömyys",
    "SVL_8_4_1": "1224/2004 Sairausvakuutuslaki, III osa, 8 luku 4 § 1 mom. Työkyvyttömyys",
    "SVL_8_4_2": "1224/2004 Sairausvakuutuslaki, III osa, 8 luku 4 § 2 mom. Työkyvyttömyys",
    "SHL_1_1": "1301/2014 Sosiaalihuoltolaki, 1 luku 1 § Lain tarkoitus",
    "SHL_1_3": "1301/2014 Sosiaalihuoltolaki, 1 luku 3 § Määritelmät",
    "SHL_1_4": "1301/2014 Sosiaalihuoltolaki, 1 luku 4 § Asiakkaan etu",
    "KEL_1_1": "568/2007 Kansaneläkelaki, I osa, 1 luku 1 § Lain tarkoitus",
    "KEL_1_2": "568/2007 Kansaneläkelaki, I osa, 1 luku 2 § Etuudet",
    "KEL_1_4": "568/2007 Kansaneläkelaki, I osa, 1 luku 4 § Suomessa asuminen",
    "VPL_1_1": "675/2023 Vammaispalvelulaki, 1 luku 1 § Lain tarkoitus",
    "VPL_1_2": "675/2023 Vammaispalvelulaki, 1 luku 2 § Lain soveltamisala ja suhde muuhun lainsäädäntöön",
    "VPL_1_3": "675/2023 Vammaispalvelulaki, 1 luku 3 § Vammaisen henkilön osallisuuden tukeminen asiakasprosessissa",
    "VPL_1_4": "675/2023 Vammaispalvelulaki, 1 luku 4 § Palvelutarpeen arviointi ja asiakassuunnitelma",
    "LSL_1_1": "417/2007 Lastensuojelulaki, 1 luku 1 § Lain tarkoitus",
    "LSL_1_2": "417/2007 Lastensuojelulaki, 1 luku 2 § Vastuu lapsen hyvinvoinnista",
    "LSL_1_4": "417/2007 Lastensuojelulaki, 1 luku 4 § Lastensuojelun keskeiset periaatteet",
    "LSL_1_4_1": "417/2007 Lastensuojelulaki, 1 luku 4 § 1 mom. Lastensuojelun keskeiset periaatteet",
    "LSL_1_4_10": "417/2007 Lastensuojelulaki, 1 luku 4 § 10 mom. Lastensuojelun keskeiset periaatteet",
}


GOLDS = {
    "employment": {
        "fact_definition": [
            {
                "answer": "Työsopimuksesta on kyse, kun työntekijä sitoutuu henkilökohtaisesti tekemään työtä työnantajan lukuun tämän johdon ja valvonnan alaisena palkkaa tai muuta vastiketta vastaan. Työ voi kuulua lain piiriin myös silloin, kun vastikkeesta ei ole nimenomaisesti sovittu, jos työ ei tosiasiallisesti ole vastikkeetonta.",
                "citations": [CIT["TSL_1_1_1"], CIT["TSL_1_1_2"]],
            },
            {
                "answer": "Työaikaa on työhön käytetty aika ja aika, jolloin työntekijän on oltava työntekopaikalla työnantajan käytettävissä. Pelkkä matkustusaika ei yleensä ole työaikaa, ellei sitä samalla pidetä työsuorituksena.",
                "citations": [CIT["TAL_2_3"]],
            },
            {
                "answer": "Täysi lomanmääräytymiskuukausi on kuukausi, jossa työntekijälle kertyy vähintään 14 työssäolopäivää tai työssäolon veroista päivää. Jos 14 päivän sääntö ei työn rytmin vuoksi sovellu, täydeksi kuukaudeksi riittää vähintään 35 työtuntia tai työssäolon veroista tuntia.",
                "citations": [CIT["VLL_2_6"]],
            },
            {
                "answer": "Työturvallisuuslain päätarkoitus on parantaa työympäristöä ja työolosuhteita työntekijöiden työkyvyn turvaamiseksi ja ylläpitämiseksi. Samalla sen tavoitteena on ehkäistä ja torjua työtapaturmia, ammattitauteja sekä muita työstä johtuvia terveyshaittoja.",
                "citations": [CIT["TTL_1_1"]],
            },
            {
                "answer": "Yhdenvertaisuuslaissa syrjintä on kiellettyä erilaista kohtelua henkilöön liittyvän syyn perusteella. Syrjintää voivat olla välitön syrjintä, välillinen syrjintä, häirintä, kohtuullisten mukautusten epääminen sekä ohje tai käsky syrjiä.",
                "citations": [CIT["YVL_3_8"], CIT["YVL_3_10"], CIT["YVL_3_13"], CIT["YVL_3_14"]],
            },
            {
                "answer": "Määräaikainen työsopimus katsotaan käytännössä toistaiseksi voimassa olevaksi, jos työnantajan aloitteesta tehdylle määräaikaisuudelle ei ole perusteltua syytä. Sama koskee ilman perusteltua syytä tehtyjä toisiaan seuraavia määräaikaisia sopimuksia.",
                "citations": [CIT["TSL_1_3_2"]],
            },
        ],
        "statute_localization": [
            {
                "answer": "Varallaoloa koskevat keskeiset säännökset löytyvät työaikalain 2 luvun 4 §:stä. Työajan yleinen määritelmä on samassa luvussa 3 §:ssä.",
                "citations": [CIT["TAL_2_4"], CIT["TAL_2_3"]],
            },
            {
                "answer": "Vuosiloman ansaintaa ja lomapäivien kertymistä arvioidaan vuosilomalain 2 luvun 5–7 §:n perusteella. Näistä 5 § koskee ansaintaa, 6 § täyttä lomanmääräytymiskuukautta ja 7 § työssäolon veroista aikaa.",
                "citations": [CIT["VLL_2_5"], CIT["VLL_2_6"], CIT["VLL_2_7"]],
            },
            {
                "answer": "Työnantajan yleinen velvollisuus huolehtia työpaikan turvallisuudesta löytyy työturvallisuuslain 2 luvun 8 §:stä. Käytännön riskien selvittäminen ja arviointi täsmentyy saman luvun 10 §:ssä.",
                "citations": [CIT["TTL_2_8"], CIT["TTL_2_10"]],
            },
            {
                "answer": "Työpaikan syrjintää kannattaa tarkistaa ensiksi yhdenvertaisuuslain 3 luvusta, erityisesti 8 §:stä alkaen. Työnantajan velvollisuudesta edistää yhdenvertaisuutta säädetään lisäksi 2 luvun 7 §:ssä.",
                "citations": [CIT["YVL_2_7"], CIT["YVL_3_8"], CIT["YVL_3_10"], CIT["YVL_3_13"]],
            },
            {
                "answer": "Koeajasta, sen enimmäispituudesta ja koeaikapurun rajoista säädetään työsopimuslain 1 luvun 4 §:ssä. Epäasialliset ja syrjivät purkuperusteet liittyvät lisäksi 2 luvun 2 §:ään.",
                "citations": [CIT["TSL_1_4_1"], CIT["TSL_1_4_2"], CIT["TSL_1_4_4"], CIT["TSL_2_2"]],
            },
            {
                "answer": "Lisä- ja ylityön perussäännökset ovat työaikalain 5 luvun 16 §:ssä. Lepoajoista säädetään 6 luvussa, erityisesti 24, 25 ja 27 §:ssä.",
                "citations": [CIT["TAL_5_16"], CIT["TAL_6_24"], CIT["TAL_6_25"], CIT["TAL_6_27"]],
            },
        ],
        "grounded_answer": [
            {
                "answer": "Pitkä poissaolo ei automaattisesti katkaise vuosiloman kertymistä. Työssäolon veroisena aikana voidaan lukea esimerkiksi sairaus- tai tapaturmapoissaoloa rajatusti, mutta lain asettamien enimmäismäärien jälkeen poissaolo ei enää samalla tavalla kerrytä lomaa.",
                "citations": [CIT["VLL_2_7_4"], CIT["VLL_2_5_1"]],
            },
            {
                "answer": "Jos työpaikalla on selvä tapaturmavaara, työnantajan on huolehdittava työn turvallisuudesta, selvitettävä ja arvioitava vaarat sekä annettava työntekijöille riittävät ohjeet ja perehdytys. Pelkkä vaaran havaitseminen ilman toimenpiteitä ei riitä.",
                "citations": [CIT["TTL_2_8"], CIT["TTL_2_10"], CIT["TTL_2_14"]],
            },
            {
                "answer": "Tilannetta pitää arvioida sen kautta, kohdellaanko jotakin ryhmää suoraan epäedullisemmin vai johtuuko haitta näennäisesti neutraalista käytännöstä. Työnantajalla on lisäksi velvollisuus arvioida työpaikan yhdenvertaisuutta ja kehittää toimintatapojaan.",
                "citations": [CIT["YVL_2_7"], CIT["YVL_3_8"], CIT["YVL_3_10"], CIT["YVL_3_13"]],
            },
            {
                "answer": "Suullinen työsopimus on laissa mahdollinen, joten pelkkä suullinen muoto ei tee sopimusta pätemättömäksi. Työsuhteen kesto arvioidaan kuitenkin 1 luvun 3 §:n mukaan, ja ilman perusteltua määräaikaisuuden syytä sopimus on lähtökohtaisesti toistaiseksi voimassa oleva.",
                "citations": [CIT["TSL_1_3_1"], CIT["TSL_1_3_2"]],
            },
            {
                "answer": "Varallaolosta voidaan sopia, mutta laki ei salli ehtoja vapaasti. Työntekijän on oltava tavoitettavissa, varallaolo ei lähtökohtaisesti ole työaikaa ellei työntekijän tarvitse olla työpaikalla tai sen läheisyydessä, ja varallaolo ei saa kohtuuttomasti haitata vapaa-ajan käyttöä.",
                "citations": [CIT["TAL_2_4_1"], CIT["TAL_2_4_2"], CIT["TAL_2_3"]],
            },
            {
                "answer": "Loman määrä riippuu täysien lomanmääräytymiskuukausien määrästä ja työsuhteen kestosta. Jos työsuhde on lomanmääräytymisvuoden loppuun mennessä jatkunut alle vuoden, lomaa kertyy kaksi arkipäivää kutakin täyttä lomanmääräytymiskuukautta kohden; muuten kertymä on kaksi ja puoli arkipäivää kuukaudessa.",
                "citations": [CIT["VLL_2_5"], CIT["VLL_2_6"]],
            },
        ],
        "scenario_application": [
            {
                "answer": "Vuokratyössä vastuut jakautuvat, mutta työn vastaanottajalla on lain mukaan keskeinen velvollisuus noudattaa työnantajaa koskevia työturvallisuussäännöksiä työn aikana. Erityisesti pitää tarkistaa perehdytys, työolosuhteiden turvallisuus ja vaarojen arviointi.",
                "citations": [CIT["TTL_1_3_1"], CIT["TTL_1_3_3"], CIT["TTL_2_8_1"], CIT["TTL_2_14"]],
            },
            {
                "answer": "Tällaiset kysymykset voivat olla syrjintäkiellon kannalta ongelmallisia, jos ne liittyvät terveydentilaan tai perhesuhteisiin ja vaikuttavat työntekijän valintaan ilman hyväksyttävää perustetta. Arviointi tehdään sekä työsopimuslain tasapuolisen kohtelun säännöksen että yhdenvertaisuuslain syrjintäkiellon perusteella.",
                "citations": [CIT["TSL_2_2"], CIT["YVL_3_8"], CIT["YVL_3_17"]],
            },
            {
                "answer": "Ensiksi pitää selvittää, oliko määräaikaisuudelle perusteltu syy. Jos työnantajan aloitteesta tehty määräaikaisuus jää ilman laissa tarkoitettua perustetta, sopimusta on pidettävä toistaiseksi voimassa olevana.",
                "citations": [CIT["TSL_1_3_2"]],
            },
            {
                "answer": "Tilanteessa pitää tarkistaa, onko kyse lisä- vai ylityöstä, perustuuko työ työnantajan aloitteeseen ja onko korvauksista sovittu tai maksettu lain mukaisesti. Lisäksi on arvioitava, toteutuvatko työntekijän päivittäiset ja viikoittaiset lepoajat.",
                "citations": [CIT["TAL_5_16_1"], CIT["TAL_6_24_1"], CIT["TAL_6_25_1"], CIT["TAL_6_27_1"]],
            },
            {
                "answer": "Alle vuoden kestäneessä työsuhteessa lomaa kertyy pääsääntöisesti kaksi arkipäivää kutakin täyttä lomanmääräytymiskuukautta kohden. Täyden kuukauden täyttyminen ratkaistaan 14 päivän tai tarvittaessa 35 tunnin säännön perusteella.",
                "citations": [CIT["VLL_2_5_1"], CIT["VLL_2_6_1"], CIT["VLL_2_6_2"]],
            },
            {
                "answer": "Ensiksi pitää selvittää, onko työnantaja arvioinut koneisiin liittyvät vaarat ja onko työntekijöille annettu riittävä opetus ja ohjaus niiden turvalliseen käyttöön. Työturvallisuuslaki velvoittaa sekä vaarojen arviointiin että asianmukaiseen perehdytykseen.",
                "citations": [CIT["TTL_2_10_1"], CIT["TTL_2_14"], CIT["TTL_2_8_1"]],
            },
        ],
        "temporal_sensitivity": [
            {
                "answer": "Jos syrjintäarvio tehdään nyt, sitä ei tehdä vanhojen käsitysten vaan voimassa olevan yhdenvertaisuuslain perusteella. Nykyinen kehikko löytyy erityisesti lain 3 luvusta, jossa määritellään syrjinnän muodot ja niiden arviointi.",
                "citations": [CIT["YVL_3_8"], CIT["YVL_3_10"], CIT["YVL_3_13"], CIT["YVL_3_14"]],
            },
            {
                "answer": "Toistuvissa määräaikaisuuksissa pitää tarkistaa sekä se, oliko määräaikaisuudelle alun perin perusteltu syy, että lasketaanko työsuhde-etuuksia varten työsuhteen kesto yhdenjaksoiseksi. Näitä arvioidaan työsopimuslain 1 luvun 3 ja 5 §:n perusteella.",
                "citations": [CIT["TSL_1_3_2"], CIT["TSL_1_5_1"]],
            },
            {
                "answer": "Nykyiset varallaoloa koskevat säännöt löytyvät vuoden 2019 työaikalaista, erityisesti 2 luvun 4 §:stä. Jos arvioit tämän päivän oikeustilaa, vanhaa työaikalakia ei käytetä ensisijaisena lähteenä.",
                "citations": [CIT["TAL_2_4"], CIT["TAL_2_3"]],
            },
            {
                "answer": "Vuosiloman kertymä arvioidaan lomanmääräytymisvuodelta, joka on 1.4.–31.3. Tämä ajanjakso ratkaisee, kuinka monta täyttä lomanmääräytymiskuukautta työntekijälle kertyy ja sovelletaanko kahden vai kahden ja puolen päivän ansaintasääntöä.",
                "citations": [CIT["VLL_1_4"], CIT["VLL_2_5"], CIT["VLL_2_6"]],
            },
            {
                "answer": "Työturvallisuuslain mukaan vaarojen selvitys ja arviointi ei ole kertaluonteinen asiakirja, vaan se on pidettävä ajan tasalla ja tarkistettava olennaisten muutosten yhteydessä. Siksi vuosia vanha arviointi ei riitä, jos työmenetelmät tai olosuhteet ovat muuttuneet.",
                "citations": [CIT["TTL_2_10_8"], CIT["TTL_2_8_1"]],
            },
            {
                "answer": "Rekrytointitilannetta on arvioitava nykyisen yhdenvertaisuuslain ja voimassa olevan työsopimuslain tasapuolisen kohtelun sääntelyn perusteella. Vanhat käytännöt eivät oikeuta vaatimuksia tai kysymyksiä, jotka nykyisin olisivat syrjiviä.",
                "citations": [CIT["YVL_3_8"], CIT["YVL_3_17"], CIT["TSL_2_2"]],
            },
        ],
    },
    "housing": {
        "fact_definition": [
            {
                "answer": "Asuinhuoneiston vuokrasopimuksesta on kyse, kun rakennus tai sen osa vuokrataan toiselle käytettäväksi asumiseen. Huoneiston käyttötarkoitus ratkaistaan sen perusteella, mikä on sovittu pääasiallinen käyttö.",
                "citations": [CIT["AHVL_1_1"]],
            },
            {
                "answer": "Osakehuoneisto on huoneisto tai muu rakennuksen tai kiinteistön osa, jonka hallintaan osakkeet tuottavat oikeuden. Myös tietyt osakehuoneiston kautta saavutettavat parvekkeet voivat kuulua osakehuoneistoon.",
                "citations": [CIT["AOYL_1_3"]],
            },
            {
                "answer": "Asuntokauppalaissa uusi asunto on asunto, jonka perustajaosakas myy rakentamisvaiheessa tai sen jälkeen, tai jonka elinkeinonharjoittaja myy otettavaksi käyttöön ensimmäistä kertaa uudis- tai korjausrakentamisen jälkeen.",
                "citations": [CIT["AKL_4_1_1"], CIT["AKL_4_1_2"], CIT["AKL_1_2_4"]],
            },
            {
                "answer": "Asumisoikeus on luonnolliselle henkilölle asumisoikeusmaksua vastaan luovutettu oikeus hallita asuinhuoneistoa ja mahdollisesti muita tiloja asumisoikeustalossa. Oikeus perustuu omistajan ja asumisoikeuden saajan väliseen asumisoikeussopimukseen.",
                "citations": [CIT["ASO_1_1"], CIT["ASO_1_7"]],
            },
            {
                "answer": "Asuntosäästäjäksi voi ryhtyä 18 vuotta täyttänyt henkilö. Myös 15 vuotta täyttänyt voi ryhtyä asuntosäästäjäksi, jos talletukset tehdään varoista, joista hän saa itse määrätä, eikä henkilöllä saa olla aiemmin hankittua asuntoa Suomessa tai ulkomailla.",
                "citations": [CIT["ASP_2_4_1"], CIT["ASP_2_4_2"]],
            },
            {
                "answer": "Valtiontakauksella tarkoitetaan valtion myöntämää toissijaista täytetakausta omistusasuntolainalle. Valtiontakauslaina on asuntolaina, jolle tällainen takaus on myönnetty.",
                "citations": [CIT["VTG_2_4"], CIT["VTG_2_5"], CIT["VTG_3_1"]],
            },
        ],
        "statute_localization": [
            {
                "answer": "Osakehuoneiston määritelmä ja oikeus luovuttaa huoneisto toisen käyttöön löytyvät asunto-osakeyhtiölain 1 luvun 3 ja 4 §:stä.",
                "citations": [CIT["AOYL_1_3"], CIT["AOYL_1_4"]],
            },
            {
                "answer": "Uuden asunnon kauppaan liittyvät ostajan suojaa ja virhevastuuta koskevat perussäännöt löytyvät asuntokauppalain 4 luvusta, erityisesti 14–17 §:stä. Luvun soveltamisala määritellään 4 luvun 1 §:ssä.",
                "citations": [CIT["AKL_4_1"], CIT["AKL_4_14"], CIT["AKL_4_15"], CIT["AKL_4_17"]],
            },
            {
                "answer": "Asumisoikeusasuntoa koskevat perusmääritelmät ja asukasvalinnan lähtökohdat löytyvät laista asumisoikeusasunnoista. Erityisesti kannattaa aloittaa 1 §:stä sekä 2 luvun 11 ja 12 §:stä.",
                "citations": [CIT["ASO_1_1"], CIT["ASO_2_11"], CIT["ASO_2_12"]],
            },
            {
                "answer": "ASP-säästämisen aloittamisesta ja talletuksista säädetään laissa asuntosäästöjärjestelmästä. Keskeiset pykälät ovat 2 luvun 3 ja 4 §.",
                "citations": [CIT["ASP_2_3"], CIT["ASP_2_4"]],
            },
            {
                "answer": "Tavallisen asuntolainan valtiontakauksen ehdot löytyvät laista asuntolainan valtiontakauksesta, erityisesti 1–4 §:stä.",
                "citations": [CIT["VTG_1"], CIT["VTG_2"], CIT["VTG_3"], CIT["VTG_4"]],
            },
            {
                "answer": "Vuokrasopimuksen kirjallisuusvaatimus ja sen vaikutus sopimuksen kestoon löytyvät asuinhuoneiston vuokrauksesta annetun lain 1 luvun 5 §:stä. Sopimuksen kestoa koskeva yleissääntö on 1 luvun 4 §:ssä.",
                "citations": [CIT["AHVL_1_5"], CIT["AHVL_1_4"]],
            },
        ],
        "grounded_answer": [
            {
                "answer": "Asuntokauppalain mukaan asunnossa voi olla virhe, jos asunto ei vastaa sovittua, ei täytä vaatimuksia tai on muuten puutteellinen. Virhe voi perustua myös siihen, että myyjä antoi virheellisiä tietoja tai jätti olennaisia tietoja antamatta ennen kauppaa.",
                "citations": [CIT["AKL_4_14"], CIT["AKL_4_15"], CIT["AKL_4_17"]],
            },
            {
                "answer": "Asumisoikeus ei ole omistamista eikä tavallista vuokrausta. Se on asumisoikeusmaksua vastaan saatu hallintaoikeus, joka perustuu kirjalliseen asumisoikeussopimukseen, ja asumisoikeuden haltija maksaa lisäksi käyttövastiketta.",
                "citations": [CIT["ASO_1_1"], CIT["ASO_1_7"], CIT["ASO_4_32"]],
            },
            {
                "answer": "Säästämisen alussa pitää tarkistaa, että henkilö voi ryhtyä asuntosäästäjäksi, säästäminen aloitetaan avaamalla asuntosäästötili ja tekemällä asuntosäästösopimus, ja tilille on tehtävä lain edellyttämät talletukset. Myöhemmässä lainansaannissa merkitystä on myös sillä, paljonko omarahoitusosuutta on kertynyt.",
                "citations": [CIT["ASP_2_3_1"], CIT["ASP_2_3_2"], CIT["ASP_2_4_1"], CIT["ASP_2_4_2"], CIT["ASP_3_12"]],
            },
            {
                "answer": "Lain perusteella omistusasuntolainaan voidaan myöntää valtion toissijainen täytetakaus. Lisäksi pitää tarkistaa, että lainalla on ensisijainen vakuus ja että kyse on lain tarkoittamasta omistusasuntolainasta.",
                "citations": [CIT["VTG_2_4"], CIT["VTG_3_1"], CIT["VTG_4_1"]],
            },
            {
                "answer": "Jos vuokrasopimusta ei ole tehty kirjallisesti, sen katsotaan lain mukaan olevan voimassa toistaiseksi. Kirjallinen muoto vaikuttaa siis suoraan siihen, voiko määräaikaisuutta näyttää toteen tällä säännöksellä.",
                "citations": [CIT["AHVL_1_5_1"]],
            },
            {
                "answer": "Asunto-osakeyhtiölain mukaan osakkeenomistajalla on lähtökohtaisesti oikeus luovuttaa osakehuoneisto kokonaan tai osaksi toisen käyttöön. Arvioinnissa on kuitenkin tarkistettava, rajoittaako laki tai yhtiöjärjestys tätä oikeutta.",
                "citations": [CIT["AOYL_1_4"], CIT["AOYL_1_3"]],
            },
        ],
        "scenario_application": [
            {
                "answer": "Perheen pitää tarkistaa, miten asumisoikeus syntyy sopimuksella ja mitä edellytyksiä valtion tukemassa kohteessa on asukasvalinnalle. Lisäksi on arvioitava käyttövastike ja asumisoikeusyhteisön asema suhteessa asumisoikeuden haltijaan.",
                "citations": [CIT["ASO_1_1"], CIT["ASO_2_11"], CIT["ASO_2_12"], CIT["ASO_4_32"]],
            },
            {
                "answer": "Ennen ensimmäisiä talletuksia pitää varmistaa, että henkilö täyttää asuntosäästäjän edellytykset, ja että säästäminen aloitetaan lain mukaisesti avaamalla asuntosäästötili ja tekemällä asuntosäästösopimus. Laissa edellytetään myös vähimmäismäärää kuukausittaisia talletuksia.",
                "citations": [CIT["ASP_2_3_1"], CIT["ASP_2_3_2"], CIT["ASP_2_4_1"], CIT["ASP_2_4_2"]],
            },
            {
                "answer": "Tilanteessa pitää tarkistaa, onko kyse lain tarkoittamasta omistusasuntolainasta, voidaanko siihen myöntää valtion toissijainen täytetakaus ja onko lainalla vaadittu ensisijainen vakuus. Vasta näiden edellytysten jälkeen voi arvioida, soveltuuko takaus kyseiseen lainaan.",
                "citations": [CIT["VTG_1"], CIT["VTG_3_1"], CIT["VTG_4_1"]],
            },
            {
                "answer": "Laki katsoo vuokrasopimuksen määräaikaa koskevan ehdon tehottomaksi, jos saman vuokralaisen kanssa sovitaan useammin kuin kahdesti peräkkäin enintään kolmen kuukauden määräajaksi. Tällöin sopimus on määräaikaehdosta huolimatta toistaiseksi voimassa oleva.",
                "citations": [CIT["AHVL_1_4_1"]],
            },
            {
                "answer": "Osakkaalla on lähtökohtaisesti oikeus luovuttaa huoneistonsa toisen käyttöön, mutta arvioinnissa on tarkistettava mahdolliset lain tai yhtiöjärjestyksen rajoitukset. Jos yhtiön toimielimet tekevät asiaan liittyviä päätöksiä, niiden on noudatettava myös osakkeenomistajien yhdenvertaisuutta.",
                "citations": [CIT["AOYL_1_4"], CIT["AOYL_1_10"]],
            },
            {
                "answer": "Ensin pitää arvioida, onko asunnossa virhe yleisen virhesäännöksen mukaan ja onko myyjä jättänyt olennaisia tietoja antamatta tai antanut virheellisiä tietoja. Lisäksi merkitystä on sillä, millaisena asunto oli vaaranvastuun siirtyessä ostajalle.",
                "citations": [CIT["AKL_4_14"], CIT["AKL_4_15"], CIT["AKL_4_17"]],
            },
        ],
        "temporal_sensitivity": [
            {
                "answer": "Laki asuntosäästöjärjestelmästä tulee voimaan 1.6.2026. Jos säästämistä arvioidaan ennen tätä päivää, vanha sääntely on vielä voimassa; jos arvioidaan 1.6.2026 jälkeen alkavaa tai jatkuvaa tilannetta, tarkistetaan uusi laki.",
                "citations": [CIT["ASP_6_43_1"], CIT["ASP_2_3"], CIT["ASP_2_4"]],
            },
            {
                "answer": "Laki asuntolainan valtiontakauksesta tulee voimaan 1.6.2026. Siksi on ensin ratkaistava, arvioidaanko tilannetta ennen vai jälkeen voimaantulon: vasta voimaantulon jälkeen nykyiset takaussäännöt löytyvät tästä laista.",
                "citations": [CIT["VTG_22_1"], CIT["VTG_3_1"], CIT["VTG_4_1"]],
            },
            {
                "answer": "Tilanne muuttuu lain näkökulmasta siinä vaiheessa, kun saman vuokralaisen kanssa on sovittu useammin kuin kahdesti peräkkäin enintään kolmen kuukauden määräajasta. Tällöin sopimusta on arvioitava toistaiseksi voimassa olevana määräaikaehdosta huolimatta.",
                "citations": [CIT["AHVL_1_4_1"]],
            },
            {
                "answer": "Jos arvioidaan tämän päivän oikeustilaa, osakehuoneistoa koskevat nykyiset säännöt löytyvät vuoden 2009 asunto-osakeyhtiölaista. Vuoden 1991 laki ei ole nykyisen arvioinnin ensisijainen lähde, kun tarkistetaan nykyisiä perussääntöjä.",
                "citations": [CIT["AOYL_1_3"], CIT["AOYL_1_4"]],
            },
            {
                "answer": "Ajallinen ero on tärkeä, koska uusi asunto ja käytetty asunto ohjautuvat eri sääntöihin. Uuteen asuntoon sovelletaan 4 luvun sääntöjä silloin, kun asunto myydään ensimmäistä kertaa uudis- tai korjausrakentamisen jälkeen, kun taas käytettyyn asuntoon sovelletaan 6 luvun sääntöjä.",
                "citations": [CIT["AKL_4_1"], CIT["AKL_6_1"]],
            },
            {
                "answer": "Jos asiaa arvioidaan nyt, lähtökohtana on vuoden 2021 laki asumisoikeusasunnoista. Vanhat ohjeet voivat perustua aiempaan sääntelyyn, joten nykyiset määritelmät, asukasvalinta ja käyttövastike pitää tarkistaa tästä laista.",
                "citations": [CIT["ASO_1_1"], CIT["ASO_2_11"], CIT["ASO_2_12"], CIT["ASO_4_32"]],
            },
        ],
    },
    "welfare": {
        "fact_definition": [
            {
                "answer": "Toimeentulotuki on sosiaalihuoltoon kuuluva viimesijainen taloudellinen tuki. Sen tarkoituksena on turvata henkilön ja perheen toimeentulo sekä ihmisarvoisen elämän kannalta vähintään välttämätön toimeentulo.",
                "citations": [CIT["TOT_1_1"]],
            },
            {
                "answer": "Työttömyysturvalaissa työttömyysetuuksia ovat työttömyyspäiväraha ja työmarkkinatuki. Työttömyyspäiväraha jakautuu peruspäivärahaan ja ansiopäivärahaan.",
                "citations": [CIT["TTLAW_1_2_1"], CIT["TTLAW_1_2_2"]],
            },
            {
                "answer": "Sairausvakuutuslain mukaan vakuutetulle voidaan korvata tarpeellisesta sairaanhoidosta aiheutuvia kustannuksia sekä lyhytaikaisesta työkyvyttömyydestä, raskaudesta ja lapsen hoidosta aiheutuvaa ansionmenetystä lain mukaisesti.",
                "citations": [CIT["SVL_1_1"], CIT["SVL_2_1"], CIT["SVL_2_2"]],
            },
            {
                "answer": "Asiakkaan etu tarkoittaa sitä, että ratkaisuissa pitää arvioida, mikä parhaiten turvaa asiakkaan hyvinvoinnin, itsenäisen suoriutumisen, oikea-aikaisen ja riittävän tuen, osallistumismahdollisuuden sekä asiakkaan kielellisen, kulttuurisen ja uskonnollisen taustan huomioon ottamisen.",
                "citations": [CIT["SHL_1_4"]],
            },
            {
                "answer": "Kansaneläkelain etuudet on lähtökohtaisesti tarkoitettu Suomessa asuville henkilöille vanhuuden ja työkyvyttömyyden ajaksi sekä Suomessa asuville leskille ja lapsille perheenhuoltajan kuoltua.",
                "citations": [CIT["KEL_1_1"], CIT["KEL_1_2"], CIT["KEL_1_4"]],
            },
            {
                "answer": "Vammaispalvelulain päätarkoitus on toteuttaa vammaisen henkilön yhdenvertaisuutta, osallisuutta ja osallistumista, tukea itsenäistä elämää ja itsemääräämisoikeutta sekä turvata yksilöllisen tarpeen mukaiset riittävät ja laadukkaat palvelut.",
                "citations": [CIT["VPL_1_1"]],
            },
        ],
        "statute_localization": [
            {
                "answer": "Työttömyysetuuksien peruslähde on työttömyysturvalaki. Etuuksien lajit löytyvät 1 luvun 2 §:stä ja palkansaajan oikeus työttömyyspäivärahaan 5 luvun 2 §:stä.",
                "citations": [CIT["TTLAW_1_2"], CIT["TTLAW_5_2"]],
            },
            {
                "answer": "Sairaanhoidon korvaukset ja lyhytaikaisen työkyvyttömyyden aikainen turva löytyvät sairausvakuutuslaista. Hoitokustannuksia koskevat erityisesti 2 luvun 1–2 § ja päivärahaetuuksia 8 luvun 1 ja 4 §.",
                "citations": [CIT["SVL_2_1"], CIT["SVL_2_2"], CIT["SVL_8_1"], CIT["SVL_8_4"]],
            },
            {
                "answer": "Sosiaalihuollon yleiset periaatteet ja asiakkaan etu löytyvät sosiaalihuoltolain 1 luvusta. Erityisesti 1 § kertoo lain tarkoituksesta ja 4 § asiakkaan edusta.",
                "citations": [CIT["SHL_1_1"], CIT["SHL_1_4"]],
            },
            {
                "answer": "Suomessa asumiseen perustuvat kansaneläke-etuudet tarkistetaan kansaneläkelain 1 luvusta. Tärkeitä ovat erityisesti 1 luvun 2 § etuuksista ja 4 § Suomessa asumisesta.",
                "citations": [CIT["KEL_1_2"], CIT["KEL_1_4"]],
            },
            {
                "answer": "Vammaisen henkilön palvelutarpeen arviointia ja asiakassuunnitelmaa koskevat säännökset löytyvät vammaispalvelulain 1 luvun 3–4 §:stä.",
                "citations": [CIT["VPL_1_3"], CIT["VPL_1_4"]],
            },
            {
                "answer": "Lastensuojelun keskeiset periaatteet ja viranomaisten vastuut löytyvät lastensuojelulain 1 luvusta. Erityisen keskeisiä ovat 2 § vastuusta lapsen hyvinvoinnista ja 4 § lastensuojelun keskeisistä periaatteista.",
                "citations": [CIT["LSL_1_2"], CIT["LSL_1_4_1"], CIT["LSL_1_4_10"]],
            },
        ],
        "grounded_answer": [
            {
                "answer": "Sairausvakuutuslaki turvaa sekä tarpeellisesta sairaanhoidosta aiheutuvien kustannusten korvaamista että lyhytaikaisen työkyvyttömyyden aiheuttaman ansionmenetyksen korvaamista. Hoitokuluissa korvattavuus ja omavastuu määräytyvät lain mukaan, ja työkyvyttömyydessä kyse voi olla sairauspäivärahasta.",
                "citations": [CIT["SVL_1_1"], CIT["SVL_2_1"], CIT["SVL_2_2"], CIT["SVL_8_1"], CIT["SVL_8_4"]],
            },
            {
                "answer": "Sosiaalihuoltolain mukaan asiakkaan etua arvioitaessa pitää tarkistaa, turvaako ratkaisu asiakkaalle oikea-aikaisen, oikeanlaisen ja riittävän tuen sekä mahdollisuuden osallistua omien asioidensa käsittelyyn. Erityistä huomiota on kiinnitettävä siihen, mikä käytännössä parhaiten toteuttaa asiakkaan edun.",
                "citations": [CIT["SHL_1_4"], CIT["SHL_1_1"]],
            },
            {
                "answer": "Kansaneläke-etuuksissa lähtökohta on Suomessa asuminen. Ensin pitää ratkaista, pidetäänkö henkilöä lain tarkoittamalla tavalla Suomessa asuvana, ja sen jälkeen voidaan katsoa, mitä etuuksia hänelle voi tulla kyseeseen.",
                "citations": [CIT["KEL_1_4"], CIT["KEL_1_1"], CIT["KEL_1_2"]],
            },
            {
                "answer": "Vammaispalvelulaissa palvelutarpeen arviointi ja asiakassuunnitelma ovat keskeisiä juuri silloin, kun palveluja tarvitaan useita. Asiakasprosessissa pitää toimia yhteistyössä vammaisen henkilön kanssa, ja arvioinnista sekä suunnitelmasta vastaa aina laissa tarkoitettu virkasuhteinen ammattihenkilö.",
                "citations": [CIT["VPL_1_3"], CIT["VPL_1_4"]],
            },
            {
                "answer": "Lastensuojelulain mukaan arvioinnissa on ensisijaisesti otettava huomioon lapsen etu. Samalla laki korostaa vanhempien ensisijaista vastuuta, varhaista puuttumista ja sitä, että ensisijaisesti käytetään avohuollon tukitoimia, jollei lapsen etu muuta vaadi.",
                "citations": [CIT["LSL_1_2"], CIT["LSL_1_4"]],
            },
            {
                "answer": "Toimeentulotuki on viimesijainen tuki, joten jonkinlainen oma tulo ei vielä yksin ratkaise asiaa. Oikeus tukeen riippuu siitä, voiko hakija tosiasiallisesti turvata toimeentulonsa työllä, muilla etuuksilla, tuloilla, varoilla tai muulla tavalla.",
                "citations": [CIT["TOT_1_2_1"], CIT["TOT_1_1"]],
            },
        ],
        "scenario_application": [
            {
                "answer": "Tilanteessa pitää tarkistaa, turvaavatko käytetyt toimintatavat asiakkaan edun, oikea-aikaisen ja riittävän tuen sekä mahdollisuuden osallistua omiin asioihinsa. Sosiaalihuoltolain näkökulmasta myös palvelujen kokonaisuus ja asiakaskeskeisyys ovat keskeisiä.",
                "citations": [CIT["SHL_1_4"], CIT["SHL_1_1"]],
            },
            {
                "answer": "Pelkkä maahanmuutto Suomeen ei vielä ratkaise etuutta. Ensin on arvioitava, pidetäänkö henkilöä kansaneläkelain tarkoittamalla tavalla Suomessa asuvana, ja vasta sen jälkeen voidaan arvioida, mitä kansaneläke-etuuksia laki mahdollisesti turvaa.",
                "citations": [CIT["KEL_1_4"], CIT["KEL_1_1"], CIT["KEL_1_2"]],
            },
            {
                "answer": "Lain mukaan palvelutarpeen arviointi ja asiakassuunnitelma ovat keskeinen osa asiakasprosessia, ja niiden tekemisestä vastaa aina virkasuhteinen ammattihenkilö. Lisäksi vammaisen henkilön osallisuutta on tuettava koko prosessin ajan.",
                "citations": [CIT["VPL_1_3"], CIT["VPL_1_4"]],
            },
            {
                "answer": "Ensin pitää arvioida lapsen etu ja se, onko lapsen turvallinen kasvuympäristö vaarantunut. Lain mukaan vanhemmilla on ensisijainen vastuu, mutta viranomaisten on tuettava perhettä riittävän varhain ja ohjattava tarvittaessa lastensuojelun piiriin.",
                "citations": [CIT["LSL_1_1"], CIT["LSL_1_2"], CIT["LSL_1_4_1"]],
            },
            {
                "answer": "Tällainen tilanne kuuluu toimeentulotuen ydinalaan, koska tuki on viimesijainen ja sen tarkoituksena on turvata ihmisarvoisen elämän kannalta välttämätön toimeentulo. Ratkaisevaa on, voiko perhe saada toimeentulonsa muista lähteistä vai onko se aidosti tuen tarpeessa.",
                "citations": [CIT["TOT_1_1"], CIT["TOT_1_2_1"]],
            },
            {
                "answer": "Työttömyysturvalain mukaan etuuden saajalla on velvollisuus toteuttaa työnhakusuunnitelmaa ja osallistua työllistymistä edistäviin toimiin. Suunnitelmasta tai toimenpiteestä kieltäytyminen tai olennainen laiminlyönti voi johtaa määräaikaiseen etuuden menettämiseen.",
                "citations": [CIT["TTLAW_1_3_2"], CIT["TTLAW_2_18_1"], CIT["TTLAW_2_18_2"], CIT["TTLAW_2_18_3"], CIT["TTLAW_2_20_1"]],
            },
        ],
        "temporal_sensitivity": [
            {
                "answer": "Ajankohta on tärkeä, koska kansaneläke-etuudet perustuvat siihen, pidetäänkö henkilöä arvioitavana aikana Suomessa asuvana. Jos asuminen on muuttunut eri aikoina, oikeus etuuksiin ratkaistaan kulloinkin voimassa olevan asumistilanteen perusteella.",
                "citations": [CIT["KEL_1_4"], CIT["KEL_1_1"]],
            },
            {
                "answer": "Jos asiaa arvioidaan nyt, tarkistus tehdään nykyisestä vammaispalvelulaista 675/2023 eikä vanhoista käytännöistä. Nykyinen laki määrittää sekä lain tarkoituksen että soveltamisalan ja asiakasprosessin lähtökohdat.",
                "citations": [CIT["VPL_1_1"], CIT["VPL_1_2"], CIT["VPL_1_3"], CIT["VPL_1_4"]],
            },
            {
                "answer": "Jos arviointi tehdään nyt, lastensuojelun periaatteet tarkistetaan voimassa olevasta lastensuojelulaista 417/2007. Vanhan lain aikaiset käytännöt eivät syrjäytä nykyisen lain lapsen etua korostavaa arviointia.",
                "citations": [CIT["LSL_1_1"], CIT["LSL_1_4"]],
            },
            {
                "answer": "Toimeentulotuki on viimesijainen tuki, joten tarve arvioidaan sen mukaan, onko hakijalla juuri kyseisenä aikana käytettävissään muita toimeentulon lähteitä. Siksi useaa kuukautta koskevassa hakemuksessa olennaista on, millainen tuen tarve kullakin arvioitavalla ajanjaksolla on ollut.",
                "citations": [CIT["TOT_1_1"], CIT["TOT_1_2_1"]],
            },
            {
                "answer": "Tämän päivän oikeutta työttömyysetuuteen arvioidaan voimassa olevan työttömyysturvalain perusteella. Aiemmat väliaikaiset covid-19-poikkeukset eivät ratkaise asiaa sellaisinaan sen jälkeen, kun niiden soveltamisaika on päättynyt.",
                "citations": [CIT["TTLAW_1_2"], CIT["TTLAW_1_3"], CIT["TTLAW_5_2"]],
            },
            {
                "answer": "Ajallinen kesto on tärkeä, koska sairauspäivärahaa maksetaan työkyvyttömyydestä aiheutuvan ansionmenetyksen ajalta ja päiväraha maksetaan lain määrittämiltä etuuspäiviltä. Siksi pitää tietää, milloin työkyvyttömyys alkaa, kuinka kauan se kestää ja miltä päiviltä etuutta voidaan maksaa.",
                "citations": [CIT["SVL_7_5"], CIT["SVL_8_1_1"], CIT["SVL_8_4_1"], CIT["SVL_8_4_2"]],
            },
        ],
    },
}


def load_slots() -> list[dict]:
    rows = []
    with SLOTS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def write_slots(rows: list[dict]) -> None:
    with SLOTS_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_gold_md(rows: list[dict]) -> str:
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        grouped.setdefault(row["domain"], {}).setdefault(row["question_type"], []).append(row)

    lines = [
        "# Finlex testset v0 gold answers",
        "",
        "This file mirrors the JSONL gold answers for manual review.",
        "",
    ]
    for domain, buckets in grouped.items():
        lines.append(f"## {domain}")
        lines.append("")
        for bucket, items in buckets.items():
            lines.append(f"### {bucket}")
            lines.append("")
            for item in sorted(items, key=lambda row: row["question_index_in_bucket"]):
                lines.append(f"- `{item['id']}`")
                lines.append(f"  Q: {item['question_fi']}")
                lines.append(f"  A: {item['gold_answer_fi']}")
                lines.append(f"  Citations: {item['gold_citations']}")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = load_slots()
    counters = {
        domain: {bucket: 0 for bucket in bucket_data}
        for domain, bucket_data in GOLDS.items()
    }

    for row in rows:
        domain = row["domain"]
        bucket = row["question_type"]
        idx = counters[domain][bucket]
        payload = GOLDS[domain][bucket][idx]
        row["gold_answer_fi"] = payload["answer"]
        row["gold_citations"] = payload["citations"]
        row["status"] = "gold_drafted"
        counters[domain][bucket] += 1

    for domain, bucket_data in GOLDS.items():
        for bucket, items in bucket_data.items():
            if counters[domain][bucket] != len(items):
                raise SystemExit(
                    f"Gold count mismatch for {domain}/{bucket}: "
                    f"{counters[domain][bucket]} vs {len(items)}"
                )

    write_slots(rows)
    GOLD_MD_PATH.write_text(build_gold_md(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
