"""Lightweight ML training pipeline for VeriFact Fake News Detector.

If `dataset/news.csv` exists, it is used for training. Otherwise, this script
automatically generates `dataset/sample_news.csv` with 220 distinct, balanced
(110 REAL / 110 FAKE) realistic articles kept well under 200 KB total.

Compares:
  1. LogisticRegression
  2. Calibrated LinearSVC (CalibratedClassifierCV with sigmoid calibration)

Automatically selects the best model, prints full evaluation metrics, and
saves the vectorizer, model, and metadata JSON into `model/`.
"""

from __future__ import annotations

import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import LinearSVC

from preprocess import clean_text, combine_title_and_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CUSTOM_DATASET_PATH = DATASET_DIR / "news.csv"
SAMPLE_DATASET_PATH = DATASET_DIR / "sample_news.csv"
MODEL_DIR = BASE_DIR / "model"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = MODEL_DIR / "model.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Label mapping: 0 = FAKE, 1 = REAL
LABEL_TO_INT = {
    "fake": 0,
    "false": 0,
    "0": 0,
    "unreliable": 0,
    "misinformation": 0,
    "hoax": 0,
    "real": 1,
    "true": 1,
    "1": 1,
    "reliable": 1,
    "legit": 1,
    "verified": 1,
}
INT_TO_LABEL = {0: "FAKE", 1: "REAL"}


def build_sample_records() -> list[dict[str, str]]:
    """Return 220 distinct, realistic, balanced news records (110 REAL, 110 FAKE)."""
    real_records: list[tuple[str, str]] = [
        # Science & Space
        (
            "NASA Telescope Captures Detailed Spectrum of Distant Exoplanet Atmosphere",
            "Astronomers using the James Webb Space Telescope published a peer-reviewed analysis detecting water vapor and carbon dioxide in the atmosphere of a temperate exoplanet located 120 light-years away. Researchers emphasized that further observations are needed before drawing conclusions about habitability.",
        ),
        (
            "ESA Approves Next-Generation Satellite Mission to Track Sea Level Rise",
            "The European Space Agency confirmed funding for two radar altimetry satellites scheduled to launch in 2029. Climate scientists said the mission will extend a continuous four-decade record of global ocean height measurements.",
        ),
        (
            "Geologists Map Previously Unknown Thermal Vent System in the Pacific",
            "An international marine research team aboard a survey vessel documented active hydrothermal vents at a depth of 3,200 meters. Findings reported in Nature Geoscience detail mineral deposits and specialized deep-sea organisms thriving around the site.",
        ),
        (
            "Physicists Achieve Longer Coherence Time in Superconducting Qubits",
            "Engineers at a university quantum laboratory announced they extended qubit stability by 28 percent using revised aluminum shielding techniques. While incremental, independent reviewers said the result lowers error rates during small-scale circuit tests.",
        ),
        (
            "Meteorologists Deploy Upgraded Radar Network Across Coastal Regions",
            "The national weather service completed installation of twelve dual-polarization Doppler radar stations designed to improve short-term rainfall and tornado warnings. Officials noted the system reduces false alarm rates during severe spring storms.",
        ),
        (
            "Archaeologists Uncover Roman-Era Grain Warehouse During Rail Construction",
            "Excavation crews working ahead of a regional commuter rail project found limestone foundations and storage amphorae dating back to the second century. Local heritage authorities said construction schedules will adjust to allow full documentation.",
        ),
        (
            "Antarctic Ice Core Study Reveals Shifts in Historic Atmospheric Methane",
            "Scientists analyzing drilled ice cylinders spanning 800,000 years found tighter correlations between natural wetland emissions and regional temperature swings. The consortium published raw datasets openly for independent verification.",
        ),
        (
            "Botanists Catalogue 42 Rare Orchid Species in Andean Cloud Forests",
            "During a two-year field survey, researchers from three universities recorded dozens of flowering species, including four previously undocumented varieties. Conservation groups urged expanded buffer zones around fragile mountain watersheds.",
        ),
        (
            "Solar Observatory Records Strongest Coronal Mass Ejection of Current Cycle",
            "Space weather forecasters issued a moderate geomagnetic storm watch after solar monitors detected a fast-moving plasma burst. Grid operators reported routine precautions and confirmed no widespread power disruptions occurred.",
        ),
        (
            "Materials Lab Develops Recyclable Polymer Composite for Wind Blades",
            "Chemists reported a resin formulation that can be chemically dissolved at moderate temperatures so glass fibers can be recovered and reused. Pilot testing with turbine manufacturers is expected to continue through next year.",
        ),
        # Health & Medicine
        (
            "Phase Three Trial Shows Updated RSV Vaccine Reduces Hospitalizations",
            "Data from a randomized, double-blind clinical trial involving 18,000 older adults found the seasonal vaccine lowered severe respiratory hospitalizations by 74 percent. Regulators announced an advisory panel will review the full safety filing next month.",
        ),
        (
            "Hospital Network Expands Telehealth Screening for Rural Stroke Patients",
            "Regional medical centers linked six rural clinics to round-the-clock neurology specialists via encrypted video links. A year-long audit showed average diagnostic response times fell from 42 minutes to 19 minutes.",
        ),
        (
            "WHO Updates Dietary Guidance on Sodium Intake and Blood Pressure",
            "The World Health Organization released updated recommendations encouraging gradual sodium reductions in packaged foods. Public health analysts noted that lower salt consumption correlates with reduced cardiovascular risk across diverse populations.",
        ),
        (
            "Longitudinal Study Links Regular Walking to Lower Cognitive Decline",
            "Researchers tracking 6,400 participants over twelve years observed slower memory loss among adults who walked briskly at least 150 minutes weekly. The authors cautioned the study shows association rather than direct causation.",
        ),
        (
            "FDA Approves Rapid Blood Test to Assist Emergency Concussion Triage",
            "Federal regulators cleared a handheld biomarker assay that measures proteins released after head trauma within fifteen minutes. Emergency physicians said the tool can help reduce unnecessary CT scans in mild cases.",
        ),
        (
            "Medical Researchers Identify Genetic Marker Tied to Drug Resistance",
            "A multicenter oncology study published in The Lancet documented a mutation that helps certain lung tumors evade standard therapy. Clinicians plan to evaluate combination regimens in upcoming phase two trials.",
        ),
        (
            "City Health Department Expands Mobile Vaccination Clinics for Seniors",
            "Municipal health officials deployed four mobile units to community centers and housing complexes ahead of winter flu season. Appointments are free and walk-in hours were extended on weekends.",
        ),
        (
            "Pediatric Association Releases Updated Screen Time Guidelines for Schools",
            "Updated advice urges districts to prioritize structured instructional use over passive classroom tablet viewing. Educators welcomed clearer benchmarks on daily breaks and sleep hygiene outreach for parents.",
        ),
        (
            "New Antibiotic Candidate Passes Early Safety Trial in Healthy Volunteers",
            "A pharmaceutical research group reported no serious adverse events in a 90-person phase one trial of a narrow-spectrum antibiotic targeting drug-resistant bacteria. Larger efficacy studies are scheduled to begin in autumn.",
        ),
        (
            "Survey Finds Rising Participation in Workplace Mental Health Programs",
            "An annual employer benefits survey of 1,200 organizations showed 68 percent now offer confidential counseling sessions without copays. Analysts attributed the shift to rising demand for preventive stress management.",
        ),
        # Economy, Business & Finance
        (
            "Central Bank Holds Benchmark Interest Rate Steady Amid Cooling Inflation",
            "Policymakers voted unanimously to keep the overnight lending rate unchanged following three consecutive months of moderating consumer price growth. The committee statement emphasized a data-dependent approach for future meetings.",
        ),
        (
            "Quarterly Manufacturing Output Rises Modestly on Automotive Demand",
            "Official industrial production figures showed a 0.6 percent monthly gain driven by higher electric vehicle assembly and semiconductor equipment orders. Supply chain managers noted steadier lead times for raw components.",
        ),
        (
            "Port Authority Reports Record Container Volume Following Channel Dredging",
            "Annual cargo statistics released Tuesday indicate freight throughput grew 7 percent after deeper berths accommodated larger vessels. Logistics firms reported shorter anchorage wait times during peak retail season.",
        ),
        (
            "Small Business Survey Notes Slight Improvement in Hiring Expectations",
            "A national federation poll of 1,500 independent owners indicated modest optimism about filling skilled trade positions this quarter. Rising insurance premiums and lease costs remained the top cited concerns.",
        ),
        (
            "Treasury Department Announces Auction Schedule for Ten-Year Notes",
            "The government debt office published next month's issuance calendar totaling 38 billion dollars in benchmark securities. Fixed-income analysts described auction sizes as largely in line with consensus forecasts.",
        ),
        (
            "Regional Rail Freight Carrier Invests in Hybrid Yard Locomotives",
            "Company executives announced a capital plan to replace twenty older diesel switchers with battery-diesel hybrid engines across three distribution hubs. Fuel savings and lower depot emissions were cited as key drivers.",
        ),
        (
            "Unemployment Rate Edges Down to 3.9 Percent in Latest Labor Report",
            "The labor statistics bureau reported net job gains of 182,000 across healthcare, engineering, and hospitality sectors. Average hourly earnings rose 0.3 percent compared with the prior month.",
        ),
        (
            "Housing Starts Stabilize as Mortgage Rates Ease From Autumn Highs",
            "Commerce department figures showed single-family construction permits ticked up 2.4 percent nationwide. Builders noted that land availability and municipal zoning timelines continue to constrain starter-home inventory.",
        ),
        (
            "Major Grocery Chain Commits to Transparent Unit Pricing Labels",
            "Retail officials confirmed digital shelf tags displaying standardized cost-per-ounce metrics will roll out across 400 stores by year-end. Consumer advocacy groups praised the measure for easing comparison shopping.",
        ),
        (
            "Agricultural Exports Grow Driven by Strong Grain Harvests in Midwest",
            "Federal trade data showed overseas shipments of wheat and soybeans rose 5 percent year over year. Commodity economists attributed the rebound to improved river barge conditions and steady Asian demand.",
        ),
        # Policy, Governance & Law
        (
            "Senate Committee Advances Bipartisan Bill on Rural Broadband Grants",
            "Lawmakers approved legislation allocating 4.2 billion dollars to extend fiber-optic service to underserved counties. The measure moves to the full chamber next month after securing support from both parties.",
        ),
        (
            "Supreme Court Agrees to Hear Appeal on Municipal Water Standards",
            "Justices scheduled oral arguments for spring in a case clarifying how federal agencies enforce drinking water thresholds against local utilities. Industry and environmental groups filed competing briefs.",
        ),
        (
            "City Council Approves Multi-Year Transit Safety and Lighting Upgrade",
            "Members voted eight to one to fund LED platform lighting, emergency intercoms, and elevator modernizations across twenty-five subway stations. Engineering bids will open next quarter.",
        ),
        (
            "State Transportation Agency Releases Draft Plan for Bridge Inspections",
            "The updated inspection manual introduces drone-assisted crack imaging alongside biennial structural audits. Public comment remains open for forty-five days before final adoption.",
        ),
        (
            "Election Commission Publishes Audit Report Confirming Voting Machine Accuracy",
            "An independent risk-limiting audit sampled paper ballots across forty counties and found exact agreement with tabulated totals within routine hand-count margins. Officials invited observers to review the methodology.",
        ),
        (
            "Parliament Ratifies Bilateral Customs Agreement to Speed Border Clearance",
            "Trade ministers signed off on digitized customs manifests intended to reduce truck inspection delays between neighboring economies. Implementation phases will start with perishable agricultural shipments.",
        ),
        (
            "Environmental Agency Sets New Methane Leak Detection Rules for Pipelines",
            "Operators must conduct quarterly infrared sensor inspections and repair significant leaks within thirty days under the finalized rule. Energy associations requested a two-year transition period for older gathering lines.",
        ),
        (
            "City Library System Extends Evening Hours After Budget Allocation",
            "Twelve neighborhood branches will remain open until nine on weekdays starting in February to accommodate students and shift workers. Trustees also funded expanded public computer workshops.",
        ),
        (
            "Aviation Regulator Updates Pilot Fatigue Monitoring Requirements",
            "Carriers operating long-haul overnight routes will adopt stricter rest-period logging following an internal safety review. Airline operations teams said schedules are being adjusted ahead of the compliance deadline.",
        ),
        (
            "Municipal Auditor Finds Improved Transparency in Public Procurement",
            "A routine performance review reported that 94 percent of city contracts above 50,000 dollars used competitive bidding procedures, up from 81 percent three years ago.",
        ),
        # Technology & Cybersecurity
        (
            "Standards Institute Finalizes Post-Quantum Encryption Specifications",
            "Cybersecurity engineers released three finalized cryptographic algorithms designed to resist future quantum computing attacks. Software vendors began publishing roadmaps to integrate hybrid TLS support.",
        ),
        (
            "Open Source Foundation Patches Critical Vulnerability in Logging Library",
            "Maintainers issued a security advisory and urgent update resolving a remote parsing flaw disclosed by independent researchers. Enterprise administrators were advised to upgrade affected deployments promptly.",
        ),
        (
            "Chipmaker Breaks Ground on Semiconductor Packaging Facility in Ohio",
            "Executives joined local officials at a construction site expected to employ 1,400 technicians once operational. Production will focus on advanced interposers for automotive and cloud processors.",
        ),
        (
            "Automakers Adopt Unified Plug Standard for Public Fast Charging",
            "Several major manufacturers announced next year's electric models will ship with interoperable charging connectors without requiring third-party adapters. Infrastructure providers welcomed reduced maintenance complexity.",
        ),
        (
            "University Researchers Release Open Benchmark for Speech Transcription",
            "Computational linguists published a multilingual evaluation suite covering regional accents and noisy environments. The dataset aims to help developers quantify accuracy gaps across underrepresented languages.",
        ),
        (
            "Cloud Provider Launches Low-Latency Data Center Powered by Wind Energy",
            "The new regional facility uses liquid cooling and long-term renewable power purchase agreements to reduce water and carbon footprints. Enterprise banking clients are scheduled to begin migrations in April.",
        ),
        (
            "Consumer Watchdog Warns Against Rising Phishing Texts Mimicking Couriers",
            "Regulators published guidance advising residents not to click unexpected parcel delivery links requesting small redelivery fees. Telecommunications firms said automated spam filtering blocked millions of messages this month.",
        ),
        (
            "Satellite Internet Firm Completes Polar Orbit Connectivity Trial",
            "Engineers demonstrated stable broadband links for maritime vessels operating above seventy degrees north latitude. Weather stations and coast guard vessels participated in the six-week evaluation.",
        ),
        (
            "Browser Vendors Agree on Shared Privacy Controls for Cross-Site Cookies",
            "Working group members released a draft specification standardizing how users limit third-party tracking tokens while preserving essential login sessions. Public feedback runs through June.",
        ),
        (
            "Robotics Team Demonstrates Warehouse Sorting Arm With Tactile Sensors",
            "Engineers unveiled a gripper outfitted with optical force sensors capable of handling fragile cardboard and glass items without crushing them. Early pilot runs reduced mis-pick rates by 18 percent.",
        ),
        # Climate, Energy & Environment
        (
            "Offshore Wind Farm Connects First 200 Megawatts to Regional Power Grid",
            "Utility operators confirmed the first array of turbines began delivering electricity after subsea cable testing completed ahead of schedule. Full commissioning of the sixty-turbine project is slated for late autumn.",
        ),
        (
            "Hydroelectric Reservoir Levels Rebound After Above-Average Winter Snowpack",
            "Water managers reported snowmelt runoff restored storage basins to 91 percent of historical capacity, reducing the likelihood of summer irrigation restrictions across agricultural valleys.",
        ),
        (
            "National Park Service Reports Recovery in Bald Eagle Nesting Pairs",
            "Annual wildlife census counts tallied 312 active nests across the watershed, marking a steady increase attributed to wetland restoration and stricter pesticide regulations.",
        ),
        (
            "Utility Completes Grid-Scale Battery Storage Site Near Retired Coal Plant",
            "The 250-megawatt lithium-iron-phosphate installation will store daytime solar surplus and discharge power during evening peak demand. Local officials noted the project reused existing substation transmission lines.",
        ),
        (
            "Forestry Officials Conduct Prescribed Burns to Reduce Wildfire Fuel Loads",
            "Trained crews cleared dry underbrush across 3,500 acres of public woodland under favorable humidity conditions. Air quality monitors stayed within moderate thresholds throughout the operation.",
        ),
        (
            "European Rail Operators Expand Overnight Sleeper Routes Across Four Capitals",
            "New cross-border timetables aim to offer lower-emission alternatives to short-haul domestic flights. Booking demand surpassed initial projections during the summer holiday window.",
        ),
        (
            "Marine Conservation Zone Established Around Seagrass Meadows",
            "Fisheries regulators prohibited bottom trawling across 180 square kilometers of shallow coastal habitat vital for juvenile fish stocks and carbon sequestration.",
        ),
        (
            "Geothermal Pilot Plant Delivers Continuous Electricity in Nevada Basin",
            "Using horizontal drilling adapted from oilfield engineering, the demonstration facility achieved steady baseload output for ninety consecutive days. Engineers will monitor reservoir cooling rates over the next year.",
        ),
        (
            "City Water Utility Cuts Distribution Leaks by 22 Percent Using Acoustic Sensors",
            "Listening devices placed along aging cast-iron mains pinpointed underground fractures before surface flooding occurred, saving an estimated 140 million gallons annually.",
        ),
        (
            "International Report Tracks Steady Drop in Utility-Scale Solar Costs",
            "Energy analysts documented a 12 percent annual decline in average installed solar prices driven by improved module efficiency and expanded polysilicon manufacturing.",
        ),
        # Education, Culture & Society
        (
            "Community Colleges Expand Apprenticeship Partnerships With Local Hospitals",
            "New two-year programs combine classroom biology coursework with paid clinical rotations for respiratory therapists and lab technicians. Administrators report high placement rates after graduation.",
        ),
        (
            "Museum Opens Digitized Archive of Nineteenth-Century Maritime Maps",
            "Curators uploaded more than 8,000 high-resolution charts and ship logs under a public educational license. Historians said the collection illuminates changing coastal trade routes.",
        ),
        (
            "Public School District Adopts Later Start Times for High School Students",
            "Following a two-year committee study, board members approved shifting first-period bells from 7:30 to 8:30 starting next fall. Bus route schedules were redesigned to maintain elementary drop-off windows.",
        ),
        (
            "Census Update Shows Continued Growth in Mid-Sized Metropolitan Areas",
            "Demographic estimates point to steady population inflows into regional hubs offering lower housing costs and expanding healthcare and logistics employment.",
        ),
        (
            "University Press Releases Open-Access Textbook Series for Introductory Physics",
            "Faculty authors published peer-reviewed digital volumes free for student download, estimating annual savings of over 200 dollars per enrollee across participating campuses.",
        ),
        (
            "Regional Symphony Announces Free Outdoor Summer Concert Series",
            "Performances will rotate through six municipal parks between June and August with accessible seating and sign-language interpretation provided at every venue.",
        ),
        (
            "Literacy Nonprofit Distributes Fifty Thousand Books to Rural Elementary Schools",
            "Funded by municipal grants and donor drives, the initiative replenished classroom libraries across eighty-five districts lacking full-time school librarians.",
        ),
        (
            "National Archives Releases Declassified Diplomatic Cables From 1974",
            "Historians received access to over 1,200 digitized memos documenting energy negotiations and maritime boundary talks. Staff cataloged the files over eighteen months.",
        ),
        (
            "Urban Planners Test Car-Free Weekend Zones in Historic Downtown District",
            "Temporary pedestrian barricades along four commercial blocks will run for six Saturdays while surveyors track foot traffic, merchant sales, and transit ridership.",
        ),
        (
            "Survey Shows Slight Increase in Volunteer Hours Among Young Adults",
            "Nonprofit sector research noted heightened participation in food banks, tutoring groups, and neighborhood tree-planting drives compared with pre-pandemic baselines.",
        ),
        # International & Transportation
        (
            "United Nations Conference Agrees on Framework for Marine Plastic Monitoring",
            "Delegates from 130 nations endorsed standardized sampling protocols to track microplastic concentrations in coastal fisheries and international shipping lanes.",
        ),
        (
            "High-Speed Rail Line Opens Connecting Two Major Coastal Ports",
            "Passenger trains running up to 250 kilometers per hour trimmed travel times from four hours to under ninety minutes. Regulators completed twelve months of signaling tests prior to launch.",
        ),
        (
            "International Air Transport Group Reports Steady Cargo Recovery",
            "Global air freight demand rose 4.8 percent compared with last year, led by electronics components and pharmaceutical cold-chain shipments across Pacific routes.",
        ),
        (
            "Diplomatic Envoys Meet in Geneva to Discuss Cross-Border River Sharing",
            "Technical delegations reviewed hydrological data and seasonal reservoir release schedules in an effort to modernize a thirty-year water-sharing treaty.",
        ),
        (
            "Port City Introduces Automated Ferry Ticketing to Reduce Boarding Queues",
            "Commuters can tap contactless bank cards or transit passes at turnstiles following a software upgrade designed to speed rush-hour vessel turnaround.",
        ),
        (
            "Regional Disaster Agency Runs Joint Earthquake Response Exercise",
            "Firefighters, hospital teams, and telecom engineers simulated a 6.8 magnitude quake to evaluate backup radio networks and temporary shelter logistics.",
        ),
        (
            "Airport Authority Completes Runway Lighting Conversion to Low-Energy LEDs",
            "The three-year upgrade lowers electricity use by 60 percent while improving approach visibility during heavy coastal fog.",
        ),
        (
            "Customs Officials Seize Counterfeit Automotive Brake Parts at Border Depot",
            "Joint inspections intercepted 4,000 mislabeled components after safety labs determined the friction pads failed standard thermal stopping tests.",
        ),
        (
            "Global Health Consortium Expands Cold-Chain Refrigeration in West Africa",
            "Solar-powered vaccine refrigerators were installed across 150 rural clinics to prevent spoilage during seasonal grid outages.",
        ),
        (
            "Civil Aviation Agency Issues Drone Delivery Corridor Guidance",
            "Updated rules outline altitude limits, transponder reporting, and noise thresholds for commercial parcel flights operating near suburban rooftops.",
        ),
        # Sports, Agriculture & Additional Verified Reports
        (
            "Olympic Committee Confirms Venue Readiness Ahead of Summer Qualifiers",
            "Inspection engineers signed off on track surfacing, pool timing gear, and spectator transit plans after completing final load assessments.",
        ),
        (
            "Agronomists Test Drought-Tolerant Wheat Varieties in Field Trials",
            "Multi-season plots showed experimental strains maintained 88 percent of normal yields under sharply reduced irrigation. Seed certification reviews are underway.",
        ),
        (
            "Food Safety Agency Updates Recall Notification System for Retailers",
            "An automated alert portal enables grocery chains to flag affected batch codes within minutes of a contamination finding, improving traceability for shoppers.",
        ),
        (
            "Professional Soccer League Introduces Semi-Automated Offside Technology",
            "High-frame-rate stadium cameras will assist referees by generating rapid 3D player position graphics, aiming to cut lengthy video review delays.",
        ),
        (
            "Precision Irrigation Sensors Lower Water Use Across Almond Orchards",
            "University extension economists documented a 19 percent drop in groundwater pumping among farms adopting soil-moisture probes paired with weather forecasts.",
        ),
        (
            "Bicycle Infrastructure Expansion Correlates With Lower Commuter Injuries",
            "A five-year traffic analysis found protected bike lanes along arterial avenues reduced cyclist collisions by 34 percent without worsening emergency response times.",
        ),
        (
            "Meteorological Center Launches Improved Seasonal Monsoon Outlook",
            "Enhanced ocean-atmosphere coupling models offer farmers regional rainfall probabilities six weeks earlier than previous forecasting bulletins.",
        ),
        (
            "National Gallery Acquires Rare Watercolor Collection for Public Display",
            "Museum trustees announced the bequest of twenty-four nineteenth-century landscapes, which will undergo conservation framing before entering permanent rotation.",
        ),
        (
            "Electric Bus Fleet Surpasses One Million Service Miles in Pilot City",
            "Transit engineers reported maintenance costs ran 24 percent below comparable diesel buses while cold-weather battery range met daily route targets.",
        ),
        (
            "Research Vessel Maps Underwater Coral Reef Along Continental Shelf",
            "Sonar bathymetry and autonomous camera sleds revealed thriving cold-water corals spanning thirty miles, prompting calls for updated shipping lane charts.",
        ),
        # 20 more distinct real news entries to reach 110
        (
            "Energy Ministry Opens Bidding for Second Phase of Solar Rooftop Subsidies",
            "Homeowners and small commercial buildings can apply for tiered rebates covering up to 25 percent of installation costs under the updated energy budget.",
        ),
        (
            "Independent Audit Reviews Hospital Emergency Room Wait Time Trends",
            "Findings indicate median triage-to-doctor waits improved slightly in mid-sized cities following expanded nurse-practitioner staffing on evening shifts.",
        ),
        (
            "Maritime Union and Port Operators Sign Five-Year Automation Accord",
            "The negotiated contract guarantees retraining funding and wage adjustments alongside phased deployment of remote-controlled gantry cranes.",
        ),
        (
            "Veterinary Researchers Track Avian Influenza Antibodies in Wild Waterfowl",
            "Routine seasonal sampling helps agriculture agencies adjust poultry biosecurity advisories before peak migration months.",
        ),
        (
            "Consumer Credit Report Shows Delinquencies Holding Near Historical Average",
            "Quarterly household debt statistics noted modest growth in auto loan balances while mortgage performance remained stable across most regions.",
        ),
        (
            "University Engineering Students Win International Solar Car Endurance Test",
            "The lightweight composite vehicle covered 2,100 kilometers on public highways using high-efficiency silicon cells and regenerative braking.",
        ),
        (
            "Public Works Crew Finishes Seismic Retrofit on Century-Old Water Tower",
            "Steel cross-bracing and flexible base joints were installed to keep emergency fire-suppression reserves intact during major ground shaking.",
        ),
        (
            "Journalism Institute Publishes Annual Report on Local News Sustainability",
            "The study surveyed 600 regional publishers and found reader memberships accounted for a growing share of newsroom operating revenue.",
        ),
        (
            "Trade Panel Reviews Anti-Dumping Tariff Petition on Steel Fasteners",
            "Economists heard testimony from domestic foundries and industrial importers before issuing preliminary findings due next quarter.",
        ),
        (
            "Telecom Regulator Approves Shared Rural Tower Access Agreement",
            "Competing mobile carriers will mount transmitters on unified poles across mountain corridors to expand emergency call coverage at lower cost.",
        ),
        (
            "Biologists Release Reintroduced River Otters Into Restored Wetland",
            "Sixteen animals fitted with harmless tracking tags were relocated from healthy populations following a decade of water-quality improvements.",
        ),
        (
            "Central Statistics Office Revises Last Year's GDP Growth Slightly Higher",
            "Updated tax filings and services-sector surveys nudged annual economic expansion from 2.1 percent to 2.3 percent.",
        ),
        (
            "Postal Service Expands Automated Parcel Lockers at Commuter Stations",
            "Officials installed eighty self-service pickup kiosks near rail platforms to reduce missed residential deliveries and lower courier idling.",
        ),
        (
            "Materials Scientists Measure Durability of Recycled Asphalt Pavements",
            "Highway test strips containing 35 percent reclaimed road aggregate performed comparably to virgin mixes after three harsh freeze-thaw winters.",
        ),
        (
            "Regional Court Rejects Bid to Block Public Transit Corridor Expansion",
            "The ruling concluded the environmental impact statement adequately addressed noise mitigation and stormwater drainage plans.",
        ),
        (
            "Dairy Cooperative Adopts Methane Capture Digesters on Twelve Farms",
            "Organic waste converted into pipeline-grade biogas now heats nearby barns and offsets purchased natural gas expenses.",
        ),
        (
            "Tech Standards Group Issues Accessibility Checklist for Mobile Banking",
            "Guidelines emphasize screen-reader labeling, higher text contrast, and simplified two-factor authentication for older account holders.",
        ),
        (
            "Fisheries Department Adjusts Seasonal Lobster Trap Limits After Survey",
            "Annual stock assessments found steady adult counts but slightly fewer juveniles, prompting a modest conservation adjustment for the upcoming season.",
        ),
        (
            "Hospital Pharmacy Implements Barcode Scanning to Prevent Dosing Errors",
            "Quality assurance data showed medication verification alerts intercepted 99 percent of potential dispensing mismatches during rollout.",
        ),
        (
            "Regional Airport Adds Quiet-Zone Seating and Nursing Suites in Terminal B",
            "Passenger feedback surveys guided the renovation, which also expanded accessible restrooms and charging counters near departure gates.",
        ),
    ]

    fake_records: list[tuple[str, str]] = [
        # Miracle cures & health hoaxes
        (
            "BREAKING: Secret Lemon and Baking Soda Drink Cures All Diseases Overnight!",
            "Shocking leaked hospital memo reveals doctors are hiding a miracle kitchen tonic that destroys every virus and tumor in 24 hours! Big pharma is terrified you will read this before it gets deleted forever. Share immediately with everyone you love!",
        ),
        (
            "EXPOSED: Common Toothpaste Contains Mind Control Microchips, Insider Warns",
            "A former secret lab whistleblower claims major brands secretly add invisible tracking dust to fluoride paste so satellites can read your thoughts. Mainstream media refuses to cover this urgent scandal!",
        ),
        (
            "Doctors Speechless! Rubbing Garlic on Your Feet Reverses Aging by 30 Years",
            "Forget expensive medicine! An ancient hidden formula discovered in a forbidden vault makes wrinkles vanish in three days guaranteed. Experts are furious because this 100 percent proven cure puts clinics out of business!",
        ),
        (
            "URGENT: Drinking Cold Water After Meals Triggers Instant Heart Failure",
            "Viral warning from an anonymous chief surgeon says icy drinks immediately freeze arteries solid. Forward this urgent alert to ten friends right now to save lives before censors erase the truth!",
        ),
        (
            "Miracle Berry Banned by Global Elites Melts 40 Pounds in One Week Without Diet",
            "A secret billionaire group bought out all farms growing this magic fruit so ordinary people stay sick. One simple pill before bed burns fat while you sleep—100 percent guaranteed with zero proof needed!",
        ),
        (
            "Leaked Document Proves Sleep Is a Hoax Invented by Mattress Cartels",
            "Classified 1952 archives leaked online allegedly prove humans only need twelve minutes of staring at a blue wall each night. Powerful corporations suppressed this bombshell discovery for decades!",
        ),
        (
            "SHOCKING: Eating Raw Onions Inside Socks Cures Complete Blindness Overnight",
            "Incredible viral miracle leaves hospitals stunned after patients tossed away glasses in 48 hours. Big medical lobbyists rushed to ban onion blogs overnight—read the forbidden guide now!",
        ),
        (
            "Wi-Fi Routers Secretly Boil Human Brains According to Suppressed Report",
            "Anonymous insiders scream that household routers emit secret mind-scrambling beams at midnight unless wrapped in copper foil and vinegar. Share this explosive warning before regulators silence it!",
        ),
        (
            "Secret Herbal Tea Erases Diabetes Forever in Just Four Days, No Prescription",
            "They do not want you to know about this backyard weed that completely rewrites blood sugar overnight. Thousands claim miracle recoveries while pharmacies desperately try to shut down this site!",
        ),
        (
            "BOMBSHELL: Bottled Water Secretly Replaced With Liquid Plastic to Shrink Organs",
            "A mysterious midnight source posted blurry photos claiming all major water companies signed a secret pact to poison customers. Wake up people and throw out every bottle immediately!",
        ),
        # Conspiracy theories & sensational hoaxes
        (
            "BREAKING: Secret Moon Base Found Hiding Giant Dinosaurs and Free Gold",
            "Fuzzy leaked telescope snapshots prove astronauts have been hiding living T-Rex herds inside underground lunar craters since 1969. Governments panic as truth finally explodes online!",
        ),
        (
            "Governments Caught Using Secret Clouds to Steal Rain and Sell It Back",
            "Unbelievable insider video allegedly reveals metallic chem-planes locking all storm clouds in giant sky vaults controlled by elites. Wake up before they charge a tax for breathing air!",
        ),
        (
            "URGENT: All Banks Secretly Shutting Down Forever This Friday Midnight",
            "Panic spreads after anonymous forum post claims every ATM will permanently delete account balances at 12:01 AM sharp. Withdraw all cash instantly and hide it under floorboards—share now!",
        ),
        (
            "EXPOSED: Underground Alien Council Controls Global Weather From Antarctica",
            "Shocking leaked transcript says giant lizard diplomats inside ice caves crank up summer heat using secret laser dials. Mainstream journalists are paid millions to hide this undeniable fact!",
        ),
        (
            "Secret Time Traveler Arrested for Trying to Warn Public About Vanishing Sun",
            "Police allegedly confiscated a glowing suitcase from a mysterious man claiming next Tuesday will be completely skipped on all calendars. Officials refuse to confirm because they fear mass panic!",
        ),
        (
            "BOMBSHELL: Popular Smartphone Update Secretly Turns Cameras Into X-Ray Scanners",
            "Viral post warns tonight's mandatory phone patch secretly lets strangers see straight through bedroom walls and read credit cards through leather wallets. Disable your phone immediately!",
        ),
        (
            "Hidden Billionaire Club Votes to Ban Coffee Worldwide Starting Monday",
            "Anonymous leaked minutes from a secret island summit claim espresso and tea will be outlawed forever and replaced with bitter synthetic mud. Stockpile coffee beans before midnight!",
        ),
        (
            "SHOCKING: Earth Officially Stops Spinning for Three Hours Next Weekend",
            "A secret astrologer nobody can verify claims cosmic magnets will pause gravity on Sunday afternoon so everyone floats like astronauts. Media hides this historic emergency!",
        ),
        (
            "EXPOSED: Traffic Lights Actually Spy Robots Harvesting Your License Soul",
            "Insider blogger swears flashing crosswalk buttons record your deepest secrets and beam them straight to offshore bunkers. Never press a crosswalk button ever again!",
        ),
        (
            "URGENT LEAK: Secret Law Gives Government Ownership of Every Household Pet",
            "Fake outrage erupts over an unverified draft bill supposedly declaring dogs and cats taxable federal property starting next week. Read the bombshell truth before they knock on your door!",
        ),
        # Fake politics, panic & viral scams
        (
            "BREAKING: President Secretly Signs Midnight Decree Making Weekends Illegal",
            "Outraged anonymous tipster claims a hidden midnight order eliminates Saturday and Sunday permanently to double factory output. Share this shocking alert immediately before it becomes law!",
        ),
        (
            "EXPOSED: Secret Ballot Boxes Stuffed by Trained Carrier Pigeons Caught on Tape",
            "Viral hoax clip with zero source claims flocks of undercover birds dropped millions of fake slips down courthouse chimneys at dawn. Authorities baffled by bombshell revelation!",
        ),
        (
            "URGENT: New Tax Charges Citizens Fifty Dollars Every Time They Flush",
            "Shocking rumor claims secret smart pipes installed overnight will send automatic bills for every bathroom trip starting tomorrow morning. Tell everyone to fight this outrageous scheme!",
        ),
        (
            "BOMBSHELL: Famous City Secretly Replaced With Giant Hologram Last Year",
            "A wild conspiracy thread insists tourists have actually been walking inside a shimmering laser projection ever since officials moved the real skyline underground. Open your eyes!",
        ),
        (
            "SHOCKING: Free Government Cash Grant Gives Every Citizen Ten Thousand Today",
            "Click immediately on this unbelievable secret portal giving away unlimited free money with no application required! Banks do not want ordinary workers claiming their instant payout!",
        ),
        (
            "EXPOSED: Secret Tunnel Links Every Fast Food Kitchen to Billionaire Submarines",
            "Unsubstantiated whistleblower claims french fries are actually cooked underwater and shot upward through vacuum tubes across the ocean. Mainstream reporters refuse to dig deeper!",
        ),
        (
            "ALERT: Secret Law Binds Homeowners to Paint Front Doors Bright Purple",
            "Viral scare story insists neighborhood inspectors will hand out huge fines next week to anyone without violet paint. Hardware stores allegedly plotted the whole hoax in secret!",
        ),
        (
            "BREAKING: Scientists Confirm Gravity Will Cost Twenty Dollars Per Month",
            "Absurd viral article claims leaked treaty puts monthly subscription fees on walking indoors while rich elites get floating discounts. Share this insanity right now!",
        ),
        (
            "EXPOSED: Hidden Spy Chips Found Inside Standard Grocery Store Bananas",
            "Outlandish social media video claims yellow peels contain vibrating nano-antennas listening to dinner conversations. Stop buying fruit until you smash every peel with a hammer!",
        ),
        (
            "URGENT: Nationwide Power Grid Permanently Deleted by Solar Flashes Tonight",
            "Terrifying unverified message warns all electricity, phones, and refrigerators will die forever after sunset with zero chance of repair. Buy fifty flashlights immediately!",
        ),
        # Fake tech, money & clickbait
        (
            "ONE WEIRD TRICK Turns Five Dollars Into Five Million Dollars Overnight!",
            "Former secret banker reveals forbidden stock loophole that billionaires hate! Guaranteed 10000 percent profit in just twelve hours—no risk, no effort, click before lawyers shut us down!",
        ),
        (
            "SHOCKING: Tech Giant Secretly Deleting All Photos Unless You Forward This Post",
            "Urgent chain message warns every user account will be wiped clean forever at midnight unless you paste this legal copyright notice on your timeline right now!",
        ),
        (
            "EXPOSED: Secret AI Already Took Over All Airports and Nobody Noticed",
            "Conspiracy channel insists human pilots retired years ago and hologram cartoons fly every jet using magic crystal batteries. Mainstream news censors the bombshell proof!",
        ),
        (
            "BREAKING: Free Unlimited Electric Power Discovered Using Only Two Potatoes and Tape",
            "Shocking banned video promises a single kitchen potato runs refrigerators, heaters, and televisions forever for zero cents! Energy giants paid billions to hide this miracle gadget!",
        ),
        (
            "ALERT: New Smartphone Charging Cable Secretly Steals Your Bank PIN Through Copper",
            "Panic spreads over fake warning claiming cheap gas-station cords magically guess banking passwords simply by touching your nightstand. Unplug everything immediately!",
        ),
        (
            "Secret Crypto Coin Backed by Lost Pirate Treasure Jumps One Million Percent",
            "Anonymous promoters claim ancient gold chests recovered in secret caves guarantee instant billionaire status for anyone wiring cash before midnight tonight. Do not miss out!",
        ),
        (
            "EXPOSED: Search Engines Secretly Reading Your Dreams While You Charge Your Phone",
            "Unverified blog warns glowing charging lights scan eyelids during sleep to sell private nightmares to advertisers. Wrap your charger in wet foil immediately!",
        ),
        (
            "BOMBSHELL: Social App Charges Five Dollars Per Message Starting Midnight",
            "Viral hoax urges millions of users to share a fake screenshot to stay free forever while claiming executives secretly enabled secret billing timers tonight!",
        ),
        (
            "Miracle App Instantly Doubles Battery Capacity Without Plugging In Ever Again",
            "Banned engineer leaks impossible phone software promising infinite electricity straight from airwaves—100 percent guaranteed! Install from this shady link before takedown!",
        ),
        (
            "SHOCKING: Car Dealers Hide Secret Switch That Doubles Fuel Mileage Instantly",
            "They do not want drivers flipping this invisible lever under the steering column that makes tanks run 900 miles per gallon forever. Share before big oil deletes this post!",
        ),
        # Fake science, nature & celebrity hoaxes
        (
            "BREAKING: Giant Underwater Pyramid Discovered Talking to Dolphins in Morse Code",
            "Blurred fake sonar screenshots claim ancient crystal walls broadcast secret prophecies to swimmers off Florida. Scientists allegedly signed gag orders to bury the story!",
        ),
        (
            "UNBELIEVABLE: Penguins Found Secretly Building Wooden Bridges in Antarctica",
            "Viral manipulated photo sparks absurd claims that emperor penguins formed an underground engineering empire planning to claim coastal towns by winter!",
        ),
        (
            "EXPOSED: Ocean Water Is Actually Just Melted Cloud Juice From Outer Space",
            "Bizarre conspiracy video insists astronauts pour giant invisible buckets over the equator every Tuesday while textbooks hide the shocking sky truth!",
        ),
        (
            "SHOCKING: Famous Mountain Secretly Hollowed Out to Store Every Missing Sock",
            "Viral satire spread as real news claims secret conveyor belts drain laundry rooms worldwide straight into a top-secret cavern beneath the Alps!",
        ),
        (
            "ALERT: Eating Chocolate Before Noon Turns Human Bones Into Soft Rubber",
            "Outrageous clickbait warning pretends fake lab tests showed cocoa melts skeletons immediately while candy bosses laugh all the way to secret bunkers!",
        ),
        (
            "BOMBSHELL: Secret Dinosaur Egg Hatched Inside Downtown Subway Station",
            "Anonymous commuter claims security locked down platform three after a six-foot glowing lizard roared at ticket machines. Zero photos exist because phones froze magically!",
        ),
        (
            "EXPOSED: Trees Are Actually Secret Wooden Antennas Built to Broadcast Rain",
            "Fringe forum thread insists ancient forests were constructed by hidden giants to spy on hikers and transmit secret wind signals to distant planets!",
        ),
        (
            "SHOCKING: Rainbows Confirmed as Secret Chemical Codes Controlling Human Moods",
            "Wild hoax message warns bright colors after storms actually spray invisible obedience mist designed to make shoppers buy extra cereal!",
        ),
        (
            "BREAKING: Giant Golden Asteroid Headed Straight for Backyard Pools Next Week",
            "Sensational rumor claims falling solid gold boulders will make every homeowner rich overnight—media hides coordinates so elites grab everything first!",
        ),
        (
            "EXPOSED: House Cats Secretly Fluent in Seven Languages and Reporting to Satellites",
            "Absurd viral article cites zero researchers while claiming purring transmits encrypted bedtime logs straight to secret agencies hovering over neighborhoods!",
        ),
        # More sensational misinformation patterns (60 more to hit 110)
        (
            "URGENT: Stop Buying Grocery Eggs Immediately Due to Secret Plastic Yolks!",
            "Terrifying viral video claims factories secretly fill shells with rubber paint that bounces like tennis balls. Mainstream outlets stay silent—warn your entire family right now!",
        ),
        (
            "BOMBSHELL: Secret Cure for Baldness Hidden Inside Ordinary Dish Soap!",
            "Shocking miracle story claims washing scalps twice with blue grease soap grows thick flowing hair in five days guaranteed. Dermatologists terrified of losing millions!",
        ),
        (
            "EXPOSED: Secret Highway Cameras Ticket Drivers Simply for Singing Too Loud",
            "Outrageous rumor alleges microphones built into mile markers fine cheerful commuters two hundred dollars automatically. Share this urgent warning before driving home!",
        ),
        (
            "BREAKING: Airline Pilots Secretly Fly Giant Circles to Hide Flat Ice Wall",
            "Conspiracy manifesto insists every transoceanic flight fakes GPS maps to prevent passengers from spotting mysterious glowing cliffs guarding the edge of Earth!",
        ),
        (
            "ALERT: Microwave Ovens Secretly Steal Half Your Intelligence Every Dinner",
            "Viral fear post asserts invisible spinning waves erase childhood memories straight through kitchen doors unless thrown in the river immediately!",
        ),
        (
            "SHOCKING: Secret Island Discovered Where Gravity Works Upside Down All Day",
            "Clickbait story promises blurred drone footage of waterfalls climbing upward into clouds while scientists frantically pay websites to hide exact coordinates!",
        ),
        (
            "EXPOSED: Popular Soda Secretly Used as Jet Fuel by Undercover Space Fleets",
            "Insane claim says brown fizzy bottles actually hide top-secret rocket boosters sold cheaply to distract the public from hidden cosmic races!",
        ),
        (
            "URGENT: Government Plans to Ban All Blue Cars Starting First of Next Month",
            "Fabricated panic bulletin falsely reports inspectors will repaint blue sedans bright yellow at owner expense. Millions fooled online in twenty-four hours!",
        ),
        (
            "Miracle Crystal Placed Under Pillows Raises IQ by 80 Points Overnight",
            "They banned this glowing purple rock after students aced every exam without studying once! Limited supply left—order now before elites confiscate the mine!",
        ),
        (
            "BOMBSHELL: Secret Treaty Replaces All Paper Money With Bottle Caps Tomorrow",
            "Wild anonymous leak warns supermarket cashiers already received secret instructions rejecting bills at noon sharp. Start hoarding soda caps immediately!",
        ),
        (
            "SHOCKING: Famous Volcano Actually Giant Secret Bakery Hiding Underground",
            "Absurd viral hoax alleges billowing steam clouds are really burned giant loaves baked by secretive billionaires preparing for endless winter!",
        ),
        (
            "EXPOSED: Sunscreens Secretly Attract Lasers From Orbiting Weather Stations",
            "Dangerous misinformation post urges beachgoers to toss away SPF lotions and rub olive grease instead while claiming doctors get secret kickbacks!",
        ),
        (
            "BREAKING: Secret Court Orders Every Citizen to Trade Old Shoes for Paper Slippers",
            "Bizarre fake decree passed around chat groups insists rubber soles violate newly invented noise taxes effective Friday morning!",
        ),
        (
            "ALERT: Poisonous Invisible Spiders Hiding Inside Every Receipt Paper Roll",
            "Panic-inducing hoax falsely warns touching store receipts transfers deadly venom straight to the heart within ten seconds. Share urgently!",
        ),
        (
            "EXPOSED: Secret Music Frequency Played in Malls Hypnotizes Buyers Instantly",
            "Conspiracy post insists background pop songs secretly command wallets to open automatically unless shoppers wear thick aluminum earmuffs!",
        ),
        (
            "SHOCKING: Drinking Vinegar Mixed With Salt Replaces Need for Blood Forever",
            "Reckless miracle hoax falsely promises homemade kitchen brines regenerate vital fluids overnight while hospitals furiously silence the secret!",
        ),
        (
            "BOMBSHELL: Secret Satellite Mirrors Are Melting Snow Only on Tuesdays",
            "Bizarre internet rumor insists mysterious orbital spotlights heat selective streets on weekdays while mainstream meteorologists pretend it is normal weather!",
        ),
        (
            "URGENT: Fake Airline Giveaway Promises Free First-Class Tickets to Everyone",
            "Share this miraculous post and tag twenty friends right now to receive five free global flights instantly! Airline bosses do not want the public knowing!",
        ),
        (
            "EXPOSED: Secret Basement Vault Holds 500-Year-Old Working Television Sets",
            "Sensational fantasy claim says monks secretly streamed live news broadcasts centuries ago using copper bowls and glowing swamp stones!",
        ),
        (
            "BREAKING: New Regulation Forces All Restaurants to Serve Soup Through Straws",
            "Laughable hoax outrage goes viral after anonymous meme account invents fake spoon ban supposedly pushed by midnight lobbyists!",
        ),
        (
            "SHOCKING: Famous Sports Trophy Found Filled With Secret Spy Microphones",
            "Baseless viral claim alleges championship cups secretly record locker room speeches and beam encrypted playbooks straight to rival nations!",
        ),
        (
            "Miracle Magnet Strapped to Gas Pipe Cuts Heating Bills by 99 Percent Instantly",
            "Forbidden physics trick terrifies utility monopolies! Clamp one cheap fridge magnet onto basement pipes and enjoy free warmth forever—100 percent guaranteed!",
        ),
        (
            "EXPOSED: Secret Society Controls Global Shoe Sizes to Make Everyone Trip",
            "Ridiculous conspiracy video claims sneaky tape-measure cartels shrink sneakers every spring so hospitals profit from scraped knees!",
        ),
        (
            "URGENT: Emergency Alert Claims Drinking Coffee Causes Magnetic Fingers",
            "Bizarre health scare asserts caffeinated beverages instantly magnetize house keys to fingertips until reversed with expensive glowing water!",
        ),
        (
            "BOMBSHELL: Secret Underwater City Found Below Public Swimming Pool",
            "Fabricated viral tale insists lifeguards accidentally opened a glowing trapdoor revealing marble avenues stretching fifty miles under downtown!",
        ),
        (
            "SHOCKING: Banned Fruit Juice Cures Broken Bones in Just Six Hours!",
            "Forget casts and hospitals! Secret tropical smoothie allegedly knits shattered bones solidly by bedtime while insurance titans panic!",
        ),
        (
            "EXPOSED: Elevators Actually Secret Time Capsules Moving Sideways Through Walls",
            "Unverified rant claims pressing lobby twice unlocks forgotten hallways where yesterday's afternoon repeats infinitely for startled riders!",
        ),
        (
            "ALERT: Free Grocery Voucher Worth One Thousand Dollars Expiring Tonight",
            "Scam chain message urges desperate shoppers to forward fake coupons immediately before greedy executives lock the secret giveaway link!",
        ),
        (
            "BREAKING: Secret Scientists Admit Clouds Are Giant Floating Cotton Balloons",
            "Absurd parody reposted as shocking fact claims planes accidentally punctured inflatable weather bags leaving dry skies across three continents!",
        ),
        (
            "EXPOSED: Ceiling Fans Spin Backward Secretly to Drain Oxygen From Bedrooms",
            "Alarming hoax message insists flipping wall switches during summer quietly suffocates sleepers unless windows stay sealed shut with duct tape!",
        ),
        (
            "SHOCKING: Eating Three Almonds at Midnight Erases All Traffic Tickets Forever",
            "Ridiculous viral post insists hidden courthouse bylaws cancel parking fines automatically whenever drivers mail crushed nuts with a secret stamp!",
        ),
        (
            "BOMBSHELL: Secret Portal Behind Mall Escalator Leads Straight to 1985",
            "Clickbait sensation cites blurry shaky video claiming teenagers stepped behind maintenance curtains and returned holding retro cassette tapes!",
        ),
        (
            "URGENT: All Toothbrushes Recalled Secretly for Emitting Radio Signals",
            "Unfounded panic alert claims electric brushes beam bathroom schedules to orbiting blimps every night at precisely three o'clock!",
        ),
        (
            "EXPOSED: Famous River Temporarily Turned Into Pure Sparkling Lemonade",
            "Doctored bright yellow photos fool readers into rushing downstream with buckets after hoaxers claim sugar trucks secretly dissolved entire bridges!",
        ),
        (
            "SHOCKING: Secret Pill Lets Anyone Master Five Foreign Languages During One Nap",
            "Overnight miracle scam guarantees instant fluency before breakfast with zero study! Big education desperately tries to ban this forbidden capsule!",
        ),
        (
            "BREAKING: City Officials Caught Replacing All Street Trees With Plastic Copies",
            "Viral hoax rumor sparks fury claiming midnight crews swapped real oaks for painted fiberglass poles to avoid sweeping autumn leaves!",
        ),
        (
            "ALERT: Secret Browser Plugin Prints Real Hundred-Dollar Bills on Home Printers",
            "Obvious fraud clickbait claims forbidden developer script overrides ink checks to generate unlimited cash immediately—share before FBI deletes it!",
        ),
        (
            "EXPOSED: Pigeons Are Secret Solar Drones Recharging on Highway Power Lines",
            "Wild internet conspiracy asserts birds vanished decades ago and robotic replacements secretly film license plates from every park bench!",
        ),
        (
            "SHOCKING: Forbidden Salt Trick Instantly Restores Rust-Eaten Cars to Brand New",
            "Mechanics furious! Rubbing two spoonfuls of secret pink salt over broken bumpers supposedly rebuilds steel frames overnight with zero welding!",
        ),
        (
            "BOMBSHELL: Secret Midnight Memo Cancels All School Exams Permanently",
            "Fake screenshot circulating among students falsely declares homework and final grades abolished nationwide starting Monday morning!",
        ),
        (
            "URGENT: Hidden Microbes in Ice Cubes Secretly Erase Short-Term Memory",
            "Sensational health hoax warns restaurant ice carries forbidden lab spores causing amnesia within minutes—boil all beverages twice immediately!",
        ),
        (
            "EXPOSED: Secret Billionaires Buying All Sunlight Rights Starting Next Quarter",
            "Outrageous clickbait claims shady international contract meters sunny afternoons while charging shaded homes outrageous monthly fees!",
        ),
        (
            "SHOCKING: Mysterious Hum Heard Underground Linked to Giant Dancing Mole Colony",
            "Absurd tabloid fabrication blames unexplained urban vibrations on mythical fifty-foot subterranean mammals tuning secret acoustic chambers!",
        ),
        (
            "BREAKING: Secret Law Forces Every Bicycle to Carry Giant Warning Horns",
            "Invented political outrage falsely insists regulators will confiscate silent bikes unless fitted with ship foghorns costing five hundred dollars!",
        ),
        (
            "ALERT: Fake Miracle Cream Claims to Erase Tattoos in Sixty Seconds Flat",
            "They hid this unbelievable kitchen lotion that supposedly vanishes permanent ink instantly with zero pain—buy right now before banned forever!",
        ),
        (
            "EXPOSED: Secret Space Elevator Already Built Inside Abandoned Office Tower",
            "Unverified whisper campaign insists corporate janitors ride silent glass shafts halfway to Mars while city inspectors look the other way!",
        ),
        (
            "SHOCKING: Drinking Tap Water While Standing Causes Instant Back Collapse",
            "Ridiculous viral health superstition asserts gravity pulls liquid straight into spine joints unless seated facing due north every time!",
        ),
        (
            "BOMBSHELL: Secret Coin Hidden Under Old Post Office Worth Ten Trillion Dollars",
            "Sensational rumor sparks frantic digging after fake historical map promises unimaginable treasure waiting beneath downtown parking meters!",
        ),
        (
            "URGENT: New Virus Spreads Directly Through Reading Unverified Social Headlines",
            "Fear-mongering chain hoax bizarrely insists computer pixels leap straight into fingertips unless readers forward warnings to fifteen contacts immediately!",
        ),
        (
            "EXPOSED: Secret Chocolate Lobby Bribed Weather Forecasters to Extend Winter",
            "Outlandish conspiracy claims hot cocoa profits depend on rigged blizzard maps keeping snowstorms roaring straight through late July!",
        ),
        (
            "SHOCKING: Miracle Foot Patch Pulls Pure Heavy Metals Out Through Heels Overnight",
            "Unproven wellness scam boasts white vinegar pads turn dark brown by morning proving massive deadly toxins magically drained away!",
        ),
        (
            "BREAKING: Secret Underwater Railway Connects London and Sydney in Two Hours",
            "Fabricated engineering bombshell insists billion-dollar ghost tubes quietly carry VIP guests under ocean trenches without airport security!",
        ),
        (
            "ALERT: Free Luxury Sports Car Giveaway Claims Unclaimed Stock Ships Today",
            "Urgent viral scam begs readers to click shady registration pages claiming factories are giving away brand-new supercars just for leaving comments!",
        ),
        (
            "EXPOSED: Secret Sound Wave Erases All Credit Card Debt When Played Loudly",
            "Dangerous nonsense video promises glowing flute recordings magically scramble bank servers worldwide—share instantly before censorship strikes!",
        ),
        (
            "SHOCKING: Famous Park Statue Caught Secretly Blinking on Live Webcam",
            "Manipulated looping video fuels wild paranormal hoax claiming stone monuments wake up every night after midnight to patrol city squares!",
        ),
        (
            "BOMBSHELL: Secret Tax Discovered on Taking Selfies Inside Public Parks",
            "Fabricated outrage headline claims automated drones snap tickets whenever tourists grin outdoors without paying monthly camera permits!",
        ),
        (
            "URGENT: Stop Using Wooden Spoons Because They Secretly Absorb Human Luck",
            "Bizarre viral warning claims antique cookware curses dinner tables and tells readers to buy overpriced magic titanium ladles immediately!",
        ),
        (
            "EXPOSED: Secret Astronaut Admits Stars Are Just Tiny Painted Lanterns",
            "Flat-earth hoax site posts fake interview claiming painted cosmic bulbs swing from hidden wires above clouds while rockets hit glass ceilings!",
        ),
        (
            "SHOCKING: Banned Spice Instantly Reverses Gray Hair Back to Jet Black in One Hour",
            "Incredible viral miracle leaves salons bankrupt! Mix kitchen pepper with secret mystery oil for guaranteed overnight youth—big beauty hides the truth!",
        ),
        (
            "BREAKING: Secret Global Council Orders All Clocks Set Back Ten Years Tonight",
            "Absurd viral hoax confuses millions claiming phones will suddenly display 2016 tomorrow morning in a desperate bid to wipe historical debts!",
        ),
    ]

    assert len(real_records) == 110, f"Expected 110 real records, got {len(real_records)}"
    assert len(fake_records) == 110, f"Expected 110 fake records, got {len(fake_records)}"

    rows: list[dict[str, str]] = []
    for title, text in real_records:
        rows.append({"title": title, "text": text, "label": "REAL"})
    for title, text in fake_records:
        rows.append({"title": title, "text": text, "label": "FAKE"})
    return rows


def generate_sample_dataset(output_path: Path = SAMPLE_DATASET_PATH) -> Path:
    """Create dataset/sample_news.csv with balanced realistic rows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(build_sample_records())
    # Shuffle deterministically so file isn't ordered by class
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024
    print(f"[DATA] Generated {output_path} ({len(df)} rows, {size_kb:.1f} KB)")
    return output_path


def load_dataset() -> tuple[pd.DataFrame, Path]:
    """Load dataset/news.csv if present, otherwise generate/load sample_news.csv."""
    if CUSTOM_DATASET_PATH.exists():
        dataset_path = CUSTOM_DATASET_PATH
        print(f"[DATA] Found custom dataset: {dataset_path}")
    else:
        if not SAMPLE_DATASET_PATH.exists():
            generate_sample_dataset(SAMPLE_DATASET_PATH)
        dataset_path = SAMPLE_DATASET_PATH
        print(f"[DATA] Using built-in dataset: {dataset_path}")

    df = pd.read_csv(dataset_path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Flexible column detection for optional user-supplied news.csv
    text_col = next((c for c in ("text", "content", "article", "body") if c in df.columns), None)
    title_col = next((c for c in ("title", "headline") if c in df.columns), None)
    label_col = next((c for c in ("label", "class", "target", "category") if c in df.columns), None)

    if label_col is None or (text_col is None and title_col is None):
        raise ValueError(
            "Dataset must contain a 'label' column and at least a 'text' or 'title' column. "
            f"Found columns: {list(df.columns)}"
        )

    titles = df[title_col].fillna("").astype(str) if title_col else pd.Series([""] * len(df))
    texts = df[text_col].fillna("").astype(str) if text_col else pd.Series([""] * len(df))

    raw_labels = df[label_col].astype(str).str.strip().str.lower()
    mapped_labels = raw_labels.map(LABEL_TO_INT)
    if mapped_labels.isna().any():
        unknown = sorted(raw_labels[mapped_labels.isna()].unique().tolist())
        raise ValueError(f"Unrecognized label values: {unknown}")

    prepared = pd.DataFrame(
        {
            "title": titles,
            "text": texts,
            "label": mapped_labels.astype(int),
        }
    )
    prepared["combined"] = [
        combine_title_and_text(t, b) for t, b in zip(prepared["title"], prepared["text"])
    ]
    prepared["cleaned"] = prepared["combined"].apply(clean_text)
    prepared = prepared[prepared["cleaned"].str.len() > 0].reset_index(drop=True)

    counts = prepared["label"].value_counts().to_dict()
    print(
        f"[DATA] Loaded {len(prepared)} valid rows | "
        f"FAKE={counts.get(0, 0)}, REAL={counts.get(1, 0)}"
    )
    return prepared, dataset_path


def evaluate_model(
    name: str,
    model: Any,
    X_train_tfidf: Any,
    y_train: np.ndarray,
    X_test_tfidf: Any,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Fit model, run 5-fold CV, and compute hold-out evaluation metrics."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(model, X_train_tfidf, y_train, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(model, X_train_tfidf, y_train, cv=cv, scoring="f1")

    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\n" + "=" * 64)
    print(f"MODEL: {name}")
    print("-" * 64)
    print(f"5-Fold CV Accuracy : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
    print(f"5-Fold CV F1-Score : {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
    print(f"Hold-Out Accuracy  : {acc:.4f}")
    print(f"Hold-Out Precision : {prec:.4f}")
    print(f"Hold-Out Recall    : {rec:.4f}")
    print(f"Hold-Out F1-Score  : {f1:.4f}")
    print("Confusion Matrix [rows=true FAKE/REAL, cols=pred FAKE/REAL]:")
    print(f"  [[TN={cm[0][0]:2d}, FP={cm[0][1]:2d}],")
    print(f"   [FN={cm[1][0]:2d}, TP={cm[1][1]:2d}]]")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[INT_TO_LABEL[0], INT_TO_LABEL[1]],
            digits=4,
            zero_division=0,
        )
    )

    return {
        "name": name,
        "model": model,
        "cv_accuracy_mean": float(cv_acc.mean()),
        "cv_accuracy_std": float(cv_acc.std()),
        "cv_f1_mean": float(cv_f1.mean()),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
    }


def train_and_save() -> dict[str, Any]:
    """Run full training, comparison, selection, and artifact saving."""
    df, dataset_path = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"].values,
        df["label"].values,
        test_size=0.20,
        random_state=42,
        stratify=df["label"].values,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        min_df=1,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(
        f"[TF-IDF] Vocabulary size: {len(vectorizer.vocabulary_)} | "
        f"Train shape: {X_train_tfidf.shape} | Test shape: {X_test_tfidf.shape}"
    )

    lr_kwargs: dict[str, Any] = {
        "max_iter": 1000,
        "random_state": 42,
        "class_weight": "balanced",
    }
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        lr_kwargs["alpha"] = round(1.0 / 1.5, 6)
    else:
        lr_kwargs["C"] = 1.5

    candidates = [
        (
            "LogisticRegression",
            LogisticRegression(**lr_kwargs),
        ),
        (
            "Calibrated LinearSVC",
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=1.0,
                    random_state=42,
                    class_weight="balanced",
                ),
                cv=5,
                method="sigmoid",
            ),
        ),
    ]

    results = [
        evaluate_model(name, clf, X_train_tfidf, y_train, X_test_tfidf, y_test)
        for name, clf in candidates
    ]

    # Select best by (Hold-out F1, CV F1, CV Accuracy); ties favor LogisticRegression
    # for direct, exact coefficient interpretability.
    results.sort(
        key=lambda r: (
            round(r["f1_score"], 6),
            round(r["cv_f1_mean"], 6),
            round(r["cv_accuracy_mean"], 6),
            1 if r["name"] == "LogisticRegression" else 0,
        ),
        reverse=True,
    )
    best = results[0]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH, compress=3)
    joblib.dump(best["model"], MODEL_PATH, compress=3)

    vec_kb = VECTORIZER_PATH.stat().st_size / 1024
    model_kb = MODEL_PATH.stat().st_size / 1024
    dataset_kb = dataset_path.stat().st_size / 1024

    metadata: dict[str, Any] = {
        "model_name": best["name"],
        "dataset_path": str(dataset_path.relative_to(BASE_DIR)),
        "dataset_size": int(len(df)),
        "dataset_size_kb": round(dataset_kb, 1),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "accuracy": round(best["accuracy"] * 100, 2),
        "precision": round(best["precision"] * 100, 2),
        "recall": round(best["recall"] * 100, 2),
        "f1_score": round(best["f1_score"] * 100, 2),
        "cv_accuracy_mean": round(best["cv_accuracy_mean"] * 100, 2),
        "cv_f1_mean": round(best["cv_f1_mean"] * 100, 2),
        "confusion_matrix": best["confusion_matrix"],
        "classes": [INT_TO_LABEL[0], INT_TO_LABEL[1]],
        "vectorizer_size_kb": round(vec_kb, 1),
        "model_size_kb": round(model_kb, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "candidates": [
            {
                "name": r["name"],
                "accuracy": round(r["accuracy"] * 100, 2),
                "precision": round(r["precision"] * 100, 2),
                "recall": round(r["recall"] * 100, 2),
                "f1_score": round(r["f1_score"] * 100, 2),
                "cv_accuracy_mean": round(r["cv_accuracy_mean"] * 100, 2),
                "cv_f1_mean": round(r["cv_f1_mean"] * 100, 2),
            }
            for r in results
        ],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 64)
    print(f"[SAVED] Best Model     : {best['name']}")
    print(f"[SAVED] Hold-out Acc   : {metadata['accuracy']:.2f}% | F1: {metadata['f1_score']:.2f}%")
    print(f"[SAVED] CV Accuracy    : {metadata['cv_accuracy_mean']:.2f}% | CV F1: {metadata['cv_f1_mean']:.2f}%")
    print(f"[SAVED] Vectorizer     : {VECTORIZER_PATH} ({vec_kb:.1f} KB)")
    print(f"[SAVED] Model          : {MODEL_PATH} ({model_kb:.1f} KB)")
    print(f"[SAVED] Metadata       : {METADATA_PATH}")
    print("=" * 64)
    return metadata


if __name__ == "__main__":
    try:
        train_and_save()
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}", file=sys.stderr)
        sys.exit(1)
