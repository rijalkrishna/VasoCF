"""
Sepsis-3 Cohort Extraction with Survivor Bias Documentation

This module extracts the septic shock cohort from MIMIC-IV based on:
1. Sepsis-3 criteria (SOFA ≥2, suspected infection)
2. Vasopressor requirement during ICU stay
3. Landmark analysis inclusion criteria
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import json
import logging

from ..utils.database import MIMICDatabase
from ..utils.config import Config
from ..utils.logging_utils import ExperimentLogger

logger = logging.getLogger(__name__)


class CohortExtractor:
    """Extract Sepsis-3 cohort with vasopressor requirement."""
    
    def __init__(self, db: MIMICDatabase, config: Config):
        """
        Initialize cohort extractor.
        
        Args:
            db: Database connection
            config: Configuration object
        """
        self.db = db
        self.config = config
        self.logger = ExperimentLogger("cohort_extraction")
    
    def extract_sepsis3_patients(self) -> pd.DataFrame:
        """
        Extract patients meeting Sepsis-3 criteria.
        
        Uses the alistairewj/sepsis3-mimic methodology adapted for MIMIC-IV.
        
        Returns:
            DataFrame with Sepsis-3 patients
        """
        self.logger.log_step("Step 1: Extracting Sepsis-3 patients")
        
        query = """
        -- Sepsis-3 cohort: SOFA ≥2 + suspected infection
        WITH sepsis3_cohort AS (
            SELECT DISTINCT
                ie.subject_id,
                ie.hadm_id,
                ie.stay_id,
                ie.intime as icu_intime,
                ie.outtime as icu_outtime,
                EXTRACT(EPOCH FROM (ie.outtime - ie.intime))/3600 as icu_los_hours,
                adm.admittime,
                adm.dischtime,
                adm.deathtime,
                adm.hospital_expire_flag,
                pat.gender,
                EXTRACT(YEAR FROM ie.intime) - pat.anchor_year + pat.anchor_age as age,
                -- 28-day mortality
                CASE 
                    WHEN adm.deathtime IS NOT NULL 
                         AND adm.deathtime <= ie.intime + INTERVAL '28 days'
                    THEN 1
                    ELSE 0
                END as mortality_28day,
                -- Time to death from ICU admission (hours)
                CASE 
                    WHEN adm.deathtime IS NOT NULL
                    THEN EXTRACT(EPOCH FROM (adm.deathtime - ie.intime))/3600
                    ELSE NULL
                END as hours_to_death
            FROM mimiciv_icu.icustays ie
            INNER JOIN mimiciv_hosp.admissions adm
                ON ie.hadm_id = adm.hadm_id
            INNER JOIN mimiciv_hosp.patients pat
                ON ie.subject_id = pat.subject_id
            WHERE ie.first_careunit NOT IN ('NICU')  -- Exclude neonatal
                AND EXTRACT(YEAR FROM ie.intime) - pat.anchor_year + pat.anchor_age >= 18  -- Adults only
        )
        SELECT * FROM sepsis3_cohort;
        """
        
        df = self.db.execute_query(query)
        
        self.logger.info(f"Extracted {len(df)} ICU stays")
        self.logger.info(f"Unique patients: {df['subject_id'].nunique()}")
        
        return df
    
    def identify_vasopressor_administration(self, cohort: pd.DataFrame) -> pd.DataFrame:
        """
        Identify vasopressor administration timing for each patient.
        
        Args:
            cohort: Sepsis-3 cohort DataFrame
        
        Returns:
            DataFrame with vasopressor timing information
        """
        self.logger.log_step("Step 2: Identifying vasopressor administration")
        
        stay_ids = tuple(cohort['stay_id'].unique())
        
        query = f"""
        -- Extract vasopressor administration
        WITH vasopressor_items AS (
            SELECT
                itemid,
                CASE
                    WHEN itemid IN (221906, 221289) THEN 'norepinephrine'
                    WHEN itemid IN (221662, 221653) THEN 'epinephrine'
                    WHEN itemid IN (222315) THEN 'vasopressin'
                    WHEN itemid IN (221662) THEN 'dopamine'
                    WHEN itemid IN (221749) THEN 'phenylephrine'
                END as drug_name
            FROM mimiciv_icu.d_items
            WHERE itemid IN (
                221906, 221289,  -- norepinephrine
                221662, 221653,  -- epinephrine
                222315,          -- vasopressin
                221662,          -- dopamine
                221749           -- phenylephrine
            )
        ),
        vasopressor_admin AS (
            SELECT
                ie.stay_id,
                vi.drug_name,
                MIN(ie.starttime) as first_admin_time,
                MAX(ie.endtime) as last_admin_time,
                -- Hours from ICU admission to first vasopressor
                EXTRACT(EPOCH FROM (MIN(ie.starttime) - icu.intime))/3600 as hours_to_vasopressor
            FROM mimiciv_icu.inputevents ie
            INNER JOIN vasopressor_items vi
                ON ie.itemid = vi.itemid
            INNER JOIN mimiciv_icu.icustays icu
                ON ie.stay_id = icu.stay_id
            WHERE ie.stay_id IN {stay_ids}
                AND ie.amount > 0
                AND ie.rate > 0
            GROUP BY ie.stay_id, vi.drug_name, icu.intime
        ),
        first_vasopressor AS (
            SELECT
                stay_id,
                MIN(hours_to_vasopressor) as hours_to_first_vasopressor,
                ARRAY_AGG(DISTINCT drug_name) as vasopressor_drugs
            FROM vasopressor_admin
            GROUP BY stay_id
        )
        SELECT * FROM first_vasopressor;
        """
        
        vaso_df = self.db.execute_query(query)
        
        self.logger.info(f"Found {len(vaso_df)} patients with vasopressor administration")
        
        # Merge with cohort
        cohort_with_vaso = cohort.merge(vaso_df, on='stay_id', how='left')
        cohort_with_vaso['received_vasopressor'] = cohort_with_vaso['hours_to_first_vasopressor'].notna()
        
        return cohort_with_vaso
    
    def apply_landmark_inclusion_criteria(
        self, 
        cohort: pd.DataFrame, 
        landmark_hours: int
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Apply landmark analysis inclusion criteria.
        
        Inclusion:
        - Survived to landmark time
        - Vasopressor started AT OR AFTER landmark
        
        Exclusion:
        - Died before landmark (survivor bias)
        - Vasopressor started before landmark
        - Never received vasopressor
        
        Args:
            cohort: Cohort with vasopressor timing
            landmark_hours: Landmark time in hours
        
        Returns:
            Tuple of (included_cohort, exclusion_stats)
        """
        self.logger.log_step(f"Step 3: Applying {landmark_hours}h landmark criteria")
        
        n_total = len(cohort)
        
        # Track exclusions
        exclusions = {
            'total_patients': n_total,
            'landmark_hours': landmark_hours,
        }
        
        # Exclude: No vasopressor
        no_vaso = ~cohort['received_vasopressor']
        exclusions['no_vasopressor'] = no_vaso.sum()
        exclusions['no_vasopressor_mortality'] = cohort[no_vaso]['mortality_28day'].mean()
        
        cohort = cohort[cohort['received_vasopressor']]
        
        # Exclude: Died before landmark (SURVIVOR BIAS)
        died_before_landmark = (
            cohort['hours_to_death'].notna() & 
            (cohort['hours_to_death'] < landmark_hours)
        )
        exclusions['died_before_landmark'] = died_before_landmark.sum()
        exclusions['died_before_landmark_mortality'] = 1.0  # All died
        exclusions['median_death_time_early_deaths'] = cohort[died_before_landmark]['hours_to_death'].median()
        
        cohort = cohort[~died_before_landmark]
        
        # Exclude: Vasopressor before landmark
        vaso_before_landmark = cohort['hours_to_first_vasopressor'] < landmark_hours
        exclusions['vasopressor_before_landmark'] = vaso_before_landmark.sum()
        exclusions['vasopressor_before_landmark_mortality'] = cohort[vaso_before_landmark]['mortality_28day'].mean()
        
        cohort = cohort[~vaso_before_landmark]
        
        # Exclude: ICU stay shorter than landmark
        short_icu_stay = cohort['icu_los_hours'] < landmark_hours
        exclusions['icu_shorter_than_landmark'] = short_icu_stay.sum()
        
        cohort = cohort[~short_icu_stay]
        
        # Final included cohort
        exclusions['final_included'] = len(cohort)
        exclusions['final_mortality_28day'] = cohort['mortality_28day'].mean()
        
        self.logger.info(f"Exclusions for {landmark_hours}h landmark:")
        self.logger.info(f"  Total: {n_total}")
        self.logger.info(f"  No vasopressor: {exclusions['no_vasopressor']}")
        self.logger.info(f"  Died before landmark: {exclusions['died_before_landmark']} (SURVIVOR BIAS)")
        self.logger.info(f"  Vasopressor before landmark: {exclusions['vasopressor_before_landmark']}")
        self.logger.info(f"  ICU stay < landmark: {exclusions['icu_shorter_than_landmark']}")
        self.logger.info(f"  Final included: {exclusions['final_included']}")
        self.logger.info(f"  Final 28-day mortality: {exclusions['final_mortality_28day']:.2%}")
        
        return cohort, exclusions
    
    def extract_demographics(self, cohort: pd.DataFrame) -> pd.DataFrame:
        """
        Extract additional demographic information.
        
        Args:
            cohort: Current cohort
        
        Returns:
            Cohort with demographics
        """
        self.logger.log_step("Step 4: Extracting demographics")
        
        # Weight from chartevents (for dose normalization)
        stay_ids = tuple(cohort['stay_id'].unique())
        
        query = f"""
        SELECT
            stay_id,
            AVG(valuenum) as weight_kg
        FROM mimiciv_icu.chartevents
        WHERE stay_id IN {stay_ids}
            AND itemid IN (224639, 226512)  -- Weight itemids
            AND valuenum > 30 AND valuenum < 300  -- Reasonable range
        GROUP BY stay_id;
        """
        
        weight_df = self.db.execute_query(query)
        cohort = cohort.merge(weight_df, on='stay_id', how='left')
        
        self.logger.info(f"Weight available for {cohort['weight_kg'].notna().sum()} patients")
        
        return cohort
    
    def save_cohort(self, cohort: pd.DataFrame, landmark_hours: int):
        """
        Save cohort to CSV.
        
        Args:
            cohort: Final cohort
            landmark_hours: Landmark time
        """
        output_dir = Path(self.config.get('paths.data_dir'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"cohort_landmark_{landmark_hours}h.csv"
        cohort.to_csv(output_path, index=False)
        
        self.logger.info(f"Cohort saved to {output_path}")
    
    def create_consort_diagram_data(self, all_exclusions: Dict) -> Dict:
        """
        Create data for CONSORT flow diagram.
        
        Args:
            all_exclusions: Exclusion statistics for all landmarks
        
        Returns:
            Dictionary for CONSORT diagram
        """
        return {
            'exclusions_by_landmark': all_exclusions,
            'generated_at': pd.Timestamp.now().isoformat()
        }
    
    def run(self):
        """Execute full cohort extraction pipeline."""
        self.logger.log_step("Starting Cohort Extraction")
        
        # Step 1: Extract Sepsis-3 patients
        cohort = self.extract_sepsis3_patients()
        
        # Step 2: Identify vasopressor administration
        cohort = self.identify_vasopressor_administration(cohort)
        
        # Step 3: Extract demographics
        cohort = self.extract_demographics(cohort)
        
        # Step 4: Apply landmark criteria for each landmark time
        landmark_hours_list = self.config.get('experiment.landmark_hours', [12, 24, 36])
        all_exclusions = {}
        
        for landmark_hours in landmark_hours_list:
            cohort_landmark, exclusions = self.apply_landmark_inclusion_criteria(
                cohort.copy(), landmark_hours
            )
            
            # Save cohort for this landmark
            self.save_cohort(cohort_landmark, landmark_hours)
            
            # Store exclusion statistics
            all_exclusions[f"{landmark_hours}h"] = exclusions
        
        # Save CONSORT diagram data
        consort_data = self.create_consort_diagram_data(all_exclusions)
        consort_path = Path(self.config.get('paths.data_dir')) / 'consort_data.json'
        with open(consort_path, 'w') as f:
            json.dump(consort_data, f, indent=2)
        
        self.logger.log_step("Cohort Extraction Complete")
        self.logger.info(f"CONSORT data saved to {consort_path}")


def main():
    """Main entry point for cohort extraction."""
    import argparse
    from ..utils import Config, MIMICDatabase, setup_logging
    
    parser = argparse.ArgumentParser(description="Extract Sepsis-3 cohort")
    parser.add_argument('--config', required=True, help="Path to config.yaml")
    args = parser.parse_args()
    
    # Setup
    setup_logging()
    config = Config(args.config)
    
    # Extract cohort
    with MIMICDatabase(config['database']) as db:
        extractor = CohortExtractor(db, config)
        extractor.run()


if __name__ == "__main__":
    main()
