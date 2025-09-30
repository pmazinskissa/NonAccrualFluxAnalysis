"""
Non-Accrual Flux Analysis Tool - AWS Bedrock Version
A Streamlit application for analyzing loan non-accrual status changes and generating narratives
Uses AWS Bedrock for AI narrative generation and reads files directly from SageMaker Studio
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import json
import boto3
from typing import Dict, List, Tuple, Optional
import os

# Page configuration
st.set_page_config(
    page_title="Non-Accrual Loan Flux Analysis Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = {}
if 'narrative' not in st.session_state:
    st.session_state.narrative = ""
if 'claude_messages' not in st.session_state:
    st.session_state.claude_messages = []
if 'current_analysis_hash' not in st.session_state:
    st.session_state.current_analysis_hash = None
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = None
if 'bedrock_client' not in st.session_state:
    st.session_state.bedrock_client = None

# File paths in SageMaker Studio
FILE_PATHS = {
    'prior': '/home/sagemaker-user/prior.xlsx',
    'current': '/home/sagemaker-user/current.xlsx',
    'sdq': '/home/sagemaker-user/sdq.xlsx'
}

class NonAccrualAnalyzer:
    """Main class for non-accrual flux analysis"""
    
    def __init__(self, prior_df: pd.DataFrame, current_df: pd.DataFrame, sdq_df: pd.DataFrame):
        self.prior_df = prior_df
        self.current_df = current_df
        self.sdq_df = sdq_df
        self.results = {}
        
    def apply_d04b_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply D04b filter (HFI loans with Fair Value Option = N)"""
        return df[(df['Loan Accounting Intent Type'] == 'HFI') & 
                  (df['Loan Fair Value Option Indicator'] == 'N')]
    
    def calculate_basic_metrics(self, apply_d04b: bool = False) -> Dict:
        """Calculate basic metrics for both periods"""
        prior = self.prior_df.copy()
        current = self.current_df.copy()
        
        if apply_d04b:
            prior = self.apply_d04b_filter(prior)
            current = self.apply_d04b_filter(current)
        
        # Filter for non-accrual loans only
        prior_nonaccrual = prior[prior['Loan Accrual Status Type'] == 'N-NonAccrual']
        current_nonaccrual = current[current['Loan Accrual Status Type'] == 'N-NonAccrual']
        
        metrics = {
            'prior_period': {
                'total_loans': len(prior),
                'nonaccrual_loans': len(prior_nonaccrual),
                'total_balance': prior['AC Aggregated Recorded Investment Ledger Balance Amount'].sum(),
                'nonaccrual_balance': prior_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum()
            },
            'current_period': {
                'total_loans': len(current),
                'nonaccrual_loans': len(current_nonaccrual),
                'total_balance': current['AC Aggregated Recorded Investment Ledger Balance Amount'].sum(),
                'nonaccrual_balance': current_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum()
            },
            'changes': {
                'loan_count_change': len(current_nonaccrual) - len(prior_nonaccrual),
                'balance_change': current_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() - 
                                  prior_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum()
            }
        }
        
        self.results['basic_metrics'] = metrics
        return metrics
    
    def analyze_nonaccrual_movements(self, apply_d04b: bool = False) -> Dict:
        """Analyze loans entering and exiting non-accrual status"""
        prior = self.prior_df.copy()
        current = self.current_df.copy()
        
        if apply_d04b:
            prior = self.apply_d04b_filter(prior)
            current = self.apply_d04b_filter(current)
        
        # Identify non-accrual loans
        prior_nonaccrual_ids = set(prior[prior['Loan Accrual Status Type'] == 'N-NonAccrual']['Loan Identifier'])
        current_nonaccrual_ids = set(current[current['Loan Accrual Status Type'] == 'N-NonAccrual']['Loan Identifier'])
        
        # Loans that entered non-accrual
        entered_ids = current_nonaccrual_ids - prior_nonaccrual_ids
        entered_loans = current[current['Loan Identifier'].isin(entered_ids)]
        
        # Loans that exited non-accrual
        exited_ids = prior_nonaccrual_ids - current_nonaccrual_ids
        exited_loans = prior[prior['Loan Identifier'].isin(exited_ids)]
        
        # Loans that remained in non-accrual
        remained_ids = prior_nonaccrual_ids & current_nonaccrual_ids
        
        movements = {
            'entered_nonaccrual': {
                'count': len(entered_loans),
                'balance': entered_loans['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(entered_loans) > 0 else 0,
                'loan_ids': list(entered_ids)[:100]  # Limit to first 100 for display
            },
            'exited_nonaccrual': {
                'count': len(exited_loans),
                'balance': exited_loans['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(exited_loans) > 0 else 0,
                'loan_ids': list(exited_ids)[:100]  # Limit to first 100 for display
            },
            'remained_nonaccrual': {
                'count': len(remained_ids),
                'prior_balance': prior[prior['Loan Identifier'].isin(remained_ids)]['AC Aggregated Recorded Investment Ledger Balance Amount'].sum(),
                'current_balance': current[current['Loan Identifier'].isin(remained_ids)]['AC Aggregated Recorded Investment Ledger Balance Amount'].sum()
            }
        }
        
        self.results['movements'] = movements
        self.results['entered_loans_df'] = entered_loans
        self.results['exited_loans_df'] = exited_loans
        
        return movements
    
    def analyze_vintage_composition(self, apply_d04b: bool = False) -> Dict:
        """Analyze vintage composition changes"""
        prior = self.prior_df.copy()
        current = self.current_df.copy()
        
        if apply_d04b:
            prior = self.apply_d04b_filter(prior)
            current = self.apply_d04b_filter(current)
        
        # Filter for non-accrual loans
        prior = prior[prior['Loan Accrual Status Type'] == 'N-NonAccrual']
        current = current[current['Loan Accrual Status Type'] == 'N-NonAccrual']
        
        # Extract origination year
        prior['Origination Year'] = pd.to_datetime(prior['Loan Origination Date']).dt.year
        current['Origination Year'] = pd.to_datetime(current['Loan Origination Date']).dt.year
        
        # Group by vintage
        prior_vintage = prior.groupby('Origination Year').agg({
            'Loan Identifier': 'count',
            'AC Aggregated Recorded Investment Ledger Balance Amount': 'sum'
        }).rename(columns={'Loan Identifier': 'Count'})
        
        current_vintage = current.groupby('Origination Year').agg({
            'Loan Identifier': 'count',
            'AC Aggregated Recorded Investment Ledger Balance Amount': 'sum'
        }).rename(columns={'Loan Identifier': 'Count'})
        
        # Merge and calculate changes
        vintage_comparison = pd.merge(
            prior_vintage, current_vintage, 
            left_index=True, right_index=True, 
            how='outer', suffixes=('_prior', '_current')
        ).fillna(0)
        
        vintage_comparison['Count_change'] = vintage_comparison['Count_current'] - vintage_comparison['Count_prior']
        vintage_comparison['Balance_change'] = (vintage_comparison['AC Aggregated Recorded Investment Ledger Balance Amount_current'] - 
                                                vintage_comparison['AC Aggregated Recorded Investment Ledger Balance Amount_prior'])
        
        self.results['vintage_composition'] = vintage_comparison
        
        return {
            'vintage_table': vintage_comparison.to_dict(),
            'significant_changes': vintage_comparison[abs(vintage_comparison['Balance_change']) > 1000000].to_dict()
        }
    
    def analyze_accounting_reclassifications(self, apply_d04b: bool = False) -> Dict:
        """Analyze HFI/HFS reclassifications and their impact on D04b population"""
        # Get loans present in both periods
        common_loans = set(self.prior_df['Loan Identifier']) & set(self.current_df['Loan Identifier'])
        
        prior_common = self.prior_df[self.prior_df['Loan Identifier'].isin(common_loans)].set_index('Loan Identifier')
        current_common = self.current_df[self.current_df['Loan Identifier'].isin(common_loans)].set_index('Loan Identifier')
        
        # Find loans with accounting intent changes
        accounting_changes = []
        d04b_impact_loans = []
        
        for loan_id in common_loans:
            if loan_id in prior_common.index and loan_id in current_common.index:
                prior_intent = prior_common.loc[loan_id, 'Loan Accounting Intent Type']
                current_intent = current_common.loc[loan_id, 'Loan Accounting Intent Type']
                prior_fv = prior_common.loc[loan_id, 'Loan Fair Value Option Indicator']
                current_fv = current_common.loc[loan_id, 'Loan Fair Value Option Indicator']
                prior_nonaccrual = prior_common.loc[loan_id, 'Loan Accrual Status Type'] == 'N-NonAccrual'
                current_nonaccrual = current_common.loc[loan_id, 'Loan Accrual Status Type'] == 'N-NonAccrual'
                
                # Track accounting intent changes
                if prior_intent != current_intent:
                    accounting_changes.append({
                        'Loan ID': loan_id,
                        'Prior Intent': prior_intent,
                        'Current Intent': current_intent,
                        'Prior Balance': prior_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                        'Current Balance': current_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                        'Is NonAccrual': current_nonaccrual
                    })
                
                # Track D04b population changes (when filter is applied)
                if apply_d04b:
                    prior_in_d04b = (prior_intent == 'HFI' and prior_fv == 'N')
                    current_in_d04b = (current_intent == 'HFI' and current_fv == 'N')
                    
                    if prior_in_d04b != current_in_d04b and (prior_nonaccrual or current_nonaccrual):
                        d04b_impact_loans.append({
                            'Loan ID': loan_id,
                            'Direction': 'Entered D04b' if current_in_d04b else 'Exited D04b',
                            'Prior Balance': prior_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                            'Current Balance': current_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                            'Is NonAccrual Prior': prior_nonaccrual,
                            'Is NonAccrual Current': current_nonaccrual
                        })
        
        reclassifications = pd.DataFrame(accounting_changes)
        d04b_impact_df = pd.DataFrame(d04b_impact_loans)
        
        # Calculate impacts
        summary = {
            'total_reclassifications': len(reclassifications),
            'HFI_to_HFS': len(reclassifications[(reclassifications['Prior Intent'] == 'HFI') & 
                                               (reclassifications['Current Intent'] == 'HFS')]) if len(reclassifications) > 0 else 0,
            'HFS_to_HFI': len(reclassifications[(reclassifications['Prior Intent'] == 'HFS') & 
                                               (reclassifications['Current Intent'] == 'HFI')]) if len(reclassifications) > 0 else 0,
            'total_balance_impact': reclassifications['Current Balance'].sum() - reclassifications['Prior Balance'].sum() if len(reclassifications) > 0 else 0
        }
        
        # Add D04b-specific impacts when filter is applied
        if apply_d04b and len(d04b_impact_df) > 0:
            entered_d04b = d04b_impact_df[d04b_impact_df['Direction'] == 'Entered D04b']
            exited_d04b = d04b_impact_df[d04b_impact_df['Direction'] == 'Exited D04b']
            
            summary['d04b_population_changes'] = {
                'loans_entered_d04b': len(entered_d04b),
                'balance_entered_d04b': entered_d04b['Current Balance'].sum() if len(entered_d04b) > 0 else 0,
                'loans_exited_d04b': len(exited_d04b),
                'balance_exited_d04b': exited_d04b['Prior Balance'].sum() if len(exited_d04b) > 0 else 0,
                'net_d04b_impact': (entered_d04b['Current Balance'].sum() if len(entered_d04b) > 0 else 0) - 
                                  (exited_d04b['Prior Balance'].sum() if len(exited_d04b) > 0 else 0)
            }
        
        self.results['accounting_reclassifications'] = summary
        self.results['reclassification_details'] = reclassifications
        self.results['d04b_impact_details'] = d04b_impact_df
        
        return summary
    
    def analyze_fair_value_changes(self, apply_d04b: bool = False) -> Dict:
        """Analyze Fair Value Option indicator changes and their impact on D04b population"""
        # Get loans present in both periods
        common_loans = set(self.prior_df['Loan Identifier']) & set(self.current_df['Loan Identifier'])
        
        prior_common = self.prior_df[self.prior_df['Loan Identifier'].isin(common_loans)].set_index('Loan Identifier')
        current_common = self.current_df[self.current_df['Loan Identifier'].isin(common_loans)].set_index('Loan Identifier')
        
        # Find loans with fair value option changes
        fv_changes = []
        d04b_fv_impact = []
        
        for loan_id in common_loans:
            if loan_id in prior_common.index and loan_id in current_common.index:
                prior_fv = prior_common.loc[loan_id, 'Loan Fair Value Option Indicator']
                current_fv = current_common.loc[loan_id, 'Loan Fair Value Option Indicator']
                prior_intent = prior_common.loc[loan_id, 'Loan Accounting Intent Type']
                current_intent = current_common.loc[loan_id, 'Loan Accounting Intent Type']
                prior_nonaccrual = prior_common.loc[loan_id, 'Loan Accrual Status Type'] == 'N-NonAccrual'
                current_nonaccrual = current_common.loc[loan_id, 'Loan Accrual Status Type'] == 'N-NonAccrual'
                
                if prior_fv != current_fv:
                    fv_changes.append({
                        'Loan ID': loan_id,
                        'Prior FV Option': prior_fv,
                        'Current FV Option': current_fv,
                        'Prior Balance': prior_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                        'Current Balance': current_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                        'Is NonAccrual': current_nonaccrual
                    })
                    
                    # Track D04b impact for HFI loans when FV changes
                    if apply_d04b and current_intent == 'HFI' and (prior_nonaccrual or current_nonaccrual):
                        if prior_fv == 'N' and current_fv == 'Y':
                            # Loan exited D04b population
                            d04b_fv_impact.append({
                                'Loan ID': loan_id,
                                'Direction': 'Exited D04b (FV N->Y)',
                                'Balance': prior_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                                'Is NonAccrual': prior_nonaccrual
                            })
                        elif prior_fv == 'Y' and current_fv == 'N':
                            # Loan entered D04b population
                            d04b_fv_impact.append({
                                'Loan ID': loan_id,
                                'Direction': 'Entered D04b (FV Y->N)',
                                'Balance': current_common.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount'],
                                'Is NonAccrual': current_nonaccrual
                            })
        
        fv_changes_df = pd.DataFrame(fv_changes)
        d04b_fv_impact_df = pd.DataFrame(d04b_fv_impact)
        
        summary = {
            'total_fv_changes': len(fv_changes_df),
            'N_to_Y': len(fv_changes_df[(fv_changes_df['Prior FV Option'] == 'N') & 
                                        (fv_changes_df['Current FV Option'] == 'Y')]) if len(fv_changes_df) > 0 else 0,
            'Y_to_N': len(fv_changes_df[(fv_changes_df['Prior FV Option'] == 'Y') & 
                                        (fv_changes_df['Current FV Option'] == 'N')]) if len(fv_changes_df) > 0 else 0,
            'total_balance_impact': fv_changes_df['Current Balance'].sum() - fv_changes_df['Prior Balance'].sum() if len(fv_changes_df) > 0 else 0
        }
        
        # Add D04b-specific FV impacts
        if apply_d04b and len(d04b_fv_impact_df) > 0:
            entered = d04b_fv_impact_df[d04b_fv_impact_df['Direction'].str.contains('Entered')]
            exited = d04b_fv_impact_df[d04b_fv_impact_df['Direction'].str.contains('Exited')]
            
            summary['d04b_fv_impact'] = {
                'loans_entered_via_fv': len(entered),
                'balance_entered_via_fv': entered['Balance'].sum() if len(entered) > 0 else 0,
                'loans_exited_via_fv': len(exited),
                'balance_exited_via_fv': exited['Balance'].sum() if len(exited) > 0 else 0
            }
        
        self.results['fair_value_changes'] = summary
        self.results['fv_change_details'] = fv_changes_df
        self.results['d04b_fv_impact_details'] = d04b_fv_impact_df
        
        return summary
    
    def identify_other_flux_drivers(self, apply_d04b: bool = False) -> Dict:
        """Identify other potential causes of flux including D04b population movements"""
        other_drivers = {}
        
        prior = self.prior_df.copy()
        current = self.current_df.copy()
        
        # Track D04b population separately if filter is applied
        if apply_d04b:
            # Get loans that meet D04b criteria
            prior_d04b = self.apply_d04b_filter(prior)
            current_d04b = self.apply_d04b_filter(current)
            
            # Get D04b population IDs
            prior_d04b_ids = set(prior_d04b['Loan Identifier'])
            current_d04b_ids = set(current_d04b['Loan Identifier'])
            
            # Loans entering D04b population (non-accrual only)
            entering_d04b_ids = current_d04b_ids - prior_d04b_ids
            entering_d04b_nonaccrual = current[(current['Loan Identifier'].isin(entering_d04b_ids)) & 
                                              (current['Loan Accrual Status Type'] == 'N-NonAccrual')]
            
            # Loans exiting D04b population (non-accrual only)
            exiting_d04b_ids = prior_d04b_ids - current_d04b_ids
            exiting_d04b_nonaccrual = prior[(prior['Loan Identifier'].isin(exiting_d04b_ids)) & 
                                           (prior['Loan Accrual Status Type'] == 'N-NonAccrual')]
            
            other_drivers['d04b_population_movements'] = {
                'entered_d04b_nonaccrual': {
                    'count': len(entering_d04b_nonaccrual),
                    'balance': entering_d04b_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(entering_d04b_nonaccrual) > 0 else 0
                },
                'exited_d04b_nonaccrual': {
                    'count': len(exiting_d04b_nonaccrual),
                    'balance': exiting_d04b_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(exiting_d04b_nonaccrual) > 0 else 0
                },
                'net_d04b_impact': (entering_d04b_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(entering_d04b_nonaccrual) > 0 else 0) - 
                                  (exiting_d04b_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(exiting_d04b_nonaccrual) > 0 else 0)
            }
            
            # Use filtered data for other calculations
            prior = prior_d04b
            current = current_d04b
        
        # New loan originations
        new_loans = set(current['Loan Identifier']) - set(prior['Loan Identifier'])
        new_nonaccrual = current[(current['Loan Identifier'].isin(new_loans)) & 
                                (current['Loan Accrual Status Type'] == 'N-NonAccrual')]
        
        # Loan payoffs/disposals
        removed_loans = set(prior['Loan Identifier']) - set(current['Loan Identifier'])
        removed_nonaccrual = prior[(prior['Loan Identifier'].isin(removed_loans)) & 
                                  (prior['Loan Accrual Status Type'] == 'N-NonAccrual')]
        
        # Balance changes for loans remaining in non-accrual
        common_nonaccrual = (set(prior[prior['Loan Accrual Status Type'] == 'N-NonAccrual']['Loan Identifier']) & 
                            set(current[current['Loan Accrual Status Type'] == 'N-NonAccrual']['Loan Identifier']))
        
        if common_nonaccrual:
            prior_balances = prior[prior['Loan Identifier'].isin(common_nonaccrual)].set_index('Loan Identifier')
            current_balances = current[current['Loan Identifier'].isin(common_nonaccrual)].set_index('Loan Identifier')
            
            balance_changes = []
            for loan_id in common_nonaccrual:
                if loan_id in prior_balances.index and loan_id in current_balances.index:
                    prior_bal = prior_balances.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount']
                    current_bal = current_balances.loc[loan_id, 'AC Aggregated Recorded Investment Ledger Balance Amount']
                    change = current_bal - prior_bal
                    
                    if abs(change) > 1000:  # Only track significant changes
                        balance_changes.append({
                            'Loan ID': loan_id,
                            'Prior Balance': prior_bal,
                            'Current Balance': current_bal,
                            'Change': change,
                            'Change %': (change / prior_bal * 100) if prior_bal != 0 else 0
                        })
            
            balance_changes_df = pd.DataFrame(balance_changes)
            
            other_drivers['amortization_accretion'] = {
                'total_impact': balance_changes_df['Change'].sum() if len(balance_changes_df) > 0 else 0,
                'loans_affected': len(balance_changes_df),
                'average_change': balance_changes_df['Change'].mean() if len(balance_changes_df) > 0 else 0
            }
        else:
            other_drivers['amortization_accretion'] = {
                'total_impact': 0,
                'loans_affected': 0,
                'average_change': 0
            }
        
        other_drivers['new_originations'] = {
            'count': len(new_nonaccrual),
            'balance': new_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(new_nonaccrual) > 0 else 0
        }
        
        other_drivers['payoffs_disposals'] = {
            'count': len(removed_nonaccrual),
            'balance': removed_nonaccrual['AC Aggregated Recorded Investment Ledger Balance Amount'].sum() if len(removed_nonaccrual) > 0 else 0
        }
        
        self.results['other_flux_drivers'] = other_drivers
        
        return other_drivers
    
    def analyze_sdq_trends(self) -> Dict:
        """Analyze SDQ/TDQ rate trends"""
        if self.sdq_df.empty:
            return {}
        
        sdq_analysis = {}
        
        # Convert Month to datetime
        self.sdq_df['Month'] = pd.to_datetime(self.sdq_df['Month'])
        
        # Sort by date
        self.sdq_df = self.sdq_df.sort_values('Month')
        
        # Calculate changes
        if len(self.sdq_df) >= 2:
            latest_month = self.sdq_df.iloc[-1]
            prior_month = self.sdq_df.iloc[-2]
            
            sdq_analysis = {
                'latest_month': latest_month['Month'].strftime('%Y-%m'),
                'latest_tdq_rate': latest_month['TDQ Rate'],
                'latest_sdq_rate': latest_month['SDQ Rate'],
                'prior_tdq_rate': prior_month['TDQ Rate'],
                'prior_sdq_rate': prior_month['SDQ Rate'],
                'tdq_change_bps': (latest_month['TDQ Rate'] - prior_month['TDQ Rate']) * 10000,
                'sdq_change_bps': (latest_month['SDQ Rate'] - prior_month['SDQ Rate']) * 10000,
                'tdq_trend': 'increasing' if latest_month['TDQ Rate'] > prior_month['TDQ Rate'] else 'decreasing',
                'sdq_trend': 'increasing' if latest_month['SDQ Rate'] > prior_month['SDQ Rate'] else 'decreasing'
            }
            
            # Calculate 3-month average if enough data
            if len(self.sdq_df) >= 3:
                recent_3mo = self.sdq_df.tail(3)
                sdq_analysis['tdq_3mo_avg'] = recent_3mo['TDQ Rate'].mean()
                sdq_analysis['sdq_3mo_avg'] = recent_3mo['SDQ Rate'].mean()
        
        self.results['sdq_analysis'] = sdq_analysis
        return sdq_analysis
    
    def generate_comprehensive_analysis(self, apply_d04b: bool = False) -> Dict:
        """Run all analyses and compile results"""
        self.calculate_basic_metrics(apply_d04b)
        self.analyze_nonaccrual_movements(apply_d04b)
        self.analyze_vintage_composition(apply_d04b)
        self.analyze_accounting_reclassifications(apply_d04b)
        self.analyze_fair_value_changes(apply_d04b)
        self.identify_other_flux_drivers(apply_d04b)
        self.analyze_sdq_trends()
        
        return self.results

def initialize_bedrock_client():
    """Initialize AWS Bedrock client"""
    try:
        # Use default credentials from IAM role in SageMaker
        client = boto3.client(
            service_name='bedrock-runtime',
            region_name='us-east-1'  # Update to your region
        )
        return client
    except Exception as e:
        st.error(f"Failed to initialize Bedrock client: {str(e)}")
        return None

def generate_bedrock_narrative(bedrock_client, model_arn: str, analysis_results: Dict, sdq_data: pd.DataFrame, apply_d04b: bool = False) -> str:
    """Generate narrative using AWS Bedrock"""
    
    if not bedrock_client:
        return "Error: Bedrock client not initialized"
    
    # Calculate key metrics for the narrative
    prior_balance = analysis_results['basic_metrics']['prior_period']['nonaccrual_balance']
    current_balance = analysis_results['basic_metrics']['current_period']['nonaccrual_balance']
    balance_change = analysis_results['basic_metrics']['changes']['balance_change']
    pct_change = (balance_change / prior_balance * 100) if prior_balance > 0 else 0
    direction = 'increase' if balance_change > 0 else 'decrease'
    
    # Build the prompt for Bedrock
    prompt_parts = [
        "You are a financial analyst preparing a regulatory disclosure narrative for non-accrual loan flux analysis.",
        "Please generate a comprehensive, professional narrative suitable for regulatory filing and management review.",
        "",
        "ANALYSIS RESULTS:",
        "",
        "Period-over-Period Comparison:",
        f"- Prior Period Non-Accrual Balance: ${prior_balance:,.2f} ({analysis_results['basic_metrics']['prior_period']['nonaccrual_loans']:,} loans)",
        f"- Current Period Non-Accrual Balance: ${current_balance:,.2f} ({analysis_results['basic_metrics']['current_period']['nonaccrual_loans']:,} loans)",
        f"- Total Dollar Change: ${balance_change:,.2f} ({pct_change:.1f}% {direction})",
        f"- Loan Count Change: {analysis_results['basic_metrics']['changes']['loan_count_change']:,} loans",
        "",
        "Movement Analysis:",
        f"- Loans Entering Non-Accrual: {analysis_results['movements']['entered_nonaccrual']['count']} loans totaling ${analysis_results['movements']['entered_nonaccrual']['balance']:,.2f}",
        f"- Loans Exiting Non-Accrual: {analysis_results['movements']['exited_nonaccrual']['count']} loans totaling ${analysis_results['movements']['exited_nonaccrual']['balance']:,.2f}",
        f"- Loans Remaining in Non-Accrual: {analysis_results['movements']['remained_nonaccrual']['count']} loans",
        f"- Balance change for remained loans: ${(analysis_results['movements']['remained_nonaccrual']['current_balance'] - analysis_results['movements']['remained_nonaccrual']['prior_balance']):,.2f}",
    ]
    
    # Add SDQ/TDQ trends if available
    if 'sdq_analysis' in analysis_results and analysis_results['sdq_analysis']:
        sdq = analysis_results['sdq_analysis']
        prompt_parts.extend([
            "",
            "Delinquency Rate Trends:",
            f"- Latest TDQ Rate: {sdq.get('latest_tdq_rate', 0)*100:.2f}% ({sdq.get('tdq_trend', 'stable')}, {abs(sdq.get('tdq_change_bps', 0)):.0f} bps change)",
            f"- Latest SDQ Rate: {sdq.get('latest_sdq_rate', 0)*100:.2f}% ({sdq.get('sdq_trend', 'stable')}, {abs(sdq.get('sdq_change_bps', 0)):.0f} bps change)",
        ])
        
        if 'tdq_3mo_avg' in sdq:
            prompt_parts.append(f"- 3-Month Average TDQ Rate: {sdq['tdq_3mo_avg']*100:.2f}%")
            prompt_parts.append(f"- 3-Month Average SDQ Rate: {sdq['sdq_3mo_avg']*100:.2f}%")
    
    # Add other drivers
    if 'other_flux_drivers' in analysis_results:
        drivers = analysis_results['other_flux_drivers']
        prompt_parts.extend([
            "",
            "Other Flux Drivers:",
            f"- New Originations (Non-accrual): {drivers['new_originations']['count']} loans (${drivers['new_originations']['balance']:,.2f})",
            f"- Payoffs/Disposals: {drivers['payoffs_disposals']['count']} loans (${drivers['payoffs_disposals']['balance']:,.2f})",
        ])
        
        if 'amortization_accretion' in drivers:
            prompt_parts.append(f"- Amortization/Accretion Impact: ${drivers['amortization_accretion']['total_impact']:,.2f} ({drivers['amortization_accretion']['loans_affected']} loans affected)")
    
    prompt_parts.extend([
        "",
        "Please create a professional regulatory disclosure narrative that includes:",
        "1. EXECUTIVE SUMMARY - State the total change and identify primary drivers",
        "2. DETAILED FLUX ANALYSIS - Explain loans entering vs exiting non-accrual",
        "3. CREDIT QUALITY INDICATORS - Discuss SDQ/TDQ rate trends and their implications",
        "4. KEY DRIVERS DISCUSSION - Rank and explain main drivers of change",
        "5. PORTFOLIO QUALITY ASSESSMENT - Overall credit quality trends",
        "6. CONCLUSION - Summarize overall portfolio position and outlook",
        "",
        "Format as a continuous professional narrative suitable for regulatory filings. Include specific numbers and percentages where relevant."
    ])
    
    analysis_summary = "\n".join(prompt_parts)
    
    try:
        # Prepare the request body for Claude via Bedrock
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2500,
            "temperature": 0.3,
            "messages": [
                {
                    "role": "user",
                    "content": analysis_summary
                }
            ]
        }
        
        # Invoke the model
        response = bedrock_client.invoke_model(
            modelId=model_arn,
            contentType='application/json',
            accept='application/json',
            body=json.dumps(request_body)
        )
        
        # Parse the response
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']
        
    except Exception as e:
        return f"Error generating narrative with Bedrock: {str(e)}"

def create_export_file(analyzer: NonAccrualAnalyzer) -> BytesIO:
    """Create Excel file with analysis results"""
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        # Basic metrics
        metrics_df = pd.DataFrame([
            ['Metric', 'Prior Period', 'Current Period', 'Change'],
            ['Total Non-Accrual Loans', 
             analyzer.results['basic_metrics']['prior_period']['nonaccrual_loans'],
             analyzer.results['basic_metrics']['current_period']['nonaccrual_loans'],
             analyzer.results['basic_metrics']['changes']['loan_count_change']],
            ['Non-Accrual Balance',
             analyzer.results['basic_metrics']['prior_period']['nonaccrual_balance'],
             analyzer.results['basic_metrics']['current_period']['nonaccrual_balance'],
             analyzer.results['basic_metrics']['changes']['balance_change']]
        ], columns=['Metric', 'Prior Period', 'Current Period', 'Change'])
        metrics_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Loans entering non-accrual
        if 'entered_loans_df' in analyzer.results and len(analyzer.results['entered_loans_df']) > 0:
            analyzer.results['entered_loans_df'].to_excel(writer, sheet_name='Entered NonAccrual', index=False)
        
        # Loans exiting non-accrual
        if 'exited_loans_df' in analyzer.results and len(analyzer.results['exited_loans_df']) > 0:
            analyzer.results['exited_loans_df'].to_excel(writer, sheet_name='Exited NonAccrual', index=False)
        
        # Vintage composition
        if 'vintage_composition' in analyzer.results:
            analyzer.results['vintage_composition'].to_excel(writer, sheet_name='Vintage Analysis')
        
        # Reclassifications
        if 'reclassification_details' in analyzer.results and len(analyzer.results['reclassification_details']) > 0:
            analyzer.results['reclassification_details'].to_excel(writer, sheet_name='Reclassifications', index=False)
        
        # Fair value changes
        if 'fv_change_details' in analyzer.results and len(analyzer.results['fv_change_details']) > 0:
            analyzer.results['fv_change_details'].to_excel(writer, sheet_name='FV Changes', index=False)
        
        # D04b impact details
        if 'd04b_impact_details' in analyzer.results and len(analyzer.results['d04b_impact_details']) > 0:
            analyzer.results['d04b_impact_details'].to_excel(writer, sheet_name='D04b Impact', index=False)
        
        # SDQ analysis
        if 'sdq_analysis' in analyzer.results and analyzer.results['sdq_analysis']:
            sdq_summary = pd.DataFrame([analyzer.results['sdq_analysis']])
            sdq_summary.to_excel(writer, sheet_name='SDQ Analysis', index=False)
    
    output.seek(0)
    return output

def prepare_loan_details_table(df: pd.DataFrame, sort_column: str = 'AC Aggregated Recorded Investment Ledger Balance Amount') -> pd.DataFrame:
    """Prepare loan details table for display"""
    if df.empty:
        return pd.DataFrame()
    
    # Select relevant columns for display
    display_columns = [
        'Loan Identifier',
        'AC Aggregated Recorded Investment Ledger Balance Amount',
        'Loan Origination Date',
        'Loan Borrower Note Rate',
        'Loan Accounting Intent Type',
        'Loan Fair Value Option Indicator',
        'Loan Mortgage Type'
    ]
    
    # Filter to columns that exist in the dataframe
    available_columns = [col for col in display_columns if col in df.columns]
    
    # Create display dataframe
    display_df = df[available_columns].copy()
    
    # Sort by balance (descending)
    display_df = display_df.sort_values(by=sort_column, ascending=False)
    
    # Format balance column
    if 'AC Aggregated Recorded Investment Ledger Balance Amount' in display_df.columns:
        display_df['Balance ($ millions)'] = display_df['AC Aggregated Recorded Investment Ledger Balance Amount'] / 1e6
        display_df = display_df.drop('AC Aggregated Recorded Investment Ledger Balance Amount', axis=1)
        
        # Reorder columns to put Balance second
        cols = display_df.columns.tolist()
        cols.remove('Balance ($ millions)')
        cols.insert(1, 'Balance ($ millions)')
        display_df = display_df[cols]
    
    # Format loan origination date
    if 'Loan Origination Date' in display_df.columns:
        display_df['Loan Origination Date'] = pd.to_datetime(display_df['Loan Origination Date']).dt.strftime('%Y-%m-%d')
    
    # Format rate column
    if 'Loan Borrower Note Rate' in display_df.columns:
        display_df['Loan Borrower Note Rate'] = display_df['Loan Borrower Note Rate'].apply(lambda x: f"{x:.2f}%")
    
    return display_df

def main():
    st.title("Non-Accrual Loan Flux Analysis Tool")
    st.markdown("---")
    
    # Initialize Bedrock client
    if 'bedrock_client' not in st.session_state or st.session_state.bedrock_client is None:
        st.session_state.bedrock_client = initialize_bedrock_client()
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Model ARN input
        model_arn = st.text_input(
            "Bedrock Model ARN",
            value="arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
            help="Enter the ARN for your Claude model in AWS Bedrock"
        )
        
        st.divider()
        
        # File Status
        st.header("Data Files Status")
        
        # Check if files exist
        file_status = {}
        for name, path in FILE_PATHS.items():
            if os.path.exists(path):
                file_status[name] = "✅ Found"
            else:
                file_status[name] = "❌ Not Found"
        
        st.info(f"Prior Period: {file_status.get('prior', '❌ Not Found')}")
        st.info(f"Current Period: {file_status.get('current', '❌ Not Found')}")
        st.info(f"SDQ Data: {file_status.get('sdq', '❌ Not Found')}")
        
        st.divider()
        
        # D04b Filter Toggle
        apply_d04b = st.checkbox(
            "Apply D04b Filter",
            help="Filter for HFI loans with Fair Value Option = N"
        )
        
        # Analysis button
        analyze_button = st.button("Run Analysis", type="primary", use_container_width=True)
        
        st.divider()
        
        # File paths info
        st.header("File Locations")
        st.code(f"""
Prior: {FILE_PATHS['prior']}
Current: {FILE_PATHS['current']}
SDQ: {FILE_PATHS['sdq']}
        """)
    
    # Main content area - Check if all files exist
    all_files_exist = all(os.path.exists(path) for path in FILE_PATHS.values())
    
    if all_files_exist:
        # Load data directly from known paths
        try:
            prior_df = pd.read_excel(FILE_PATHS['prior'])
            current_df = pd.read_excel(FILE_PATHS['current'])
            sdq_df = pd.read_excel(FILE_PATHS['sdq'])
            
            # Display data preview
            with st.expander("📊 Data Preview"):
                tab1, tab2, tab3 = st.tabs(["Prior Period", "Current Period", "SDQ Data"])
                
                with tab1:
                    st.write(f"Shape: {prior_df.shape}")
                    st.dataframe(prior_df.head(), height=200)
                
                with tab2:
                    st.write(f"Shape: {current_df.shape}")
                    st.dataframe(current_df.head(), height=200)
                
                with tab3:
                    st.write(f"Shape: {sdq_df.shape}")
                    st.dataframe(sdq_df.head(), height=200)
            
        except Exception as e:
            st.error(f"Error loading files: {str(e)}")
            st.stop()
        
        if analyze_button:
            with st.spinner("Running comprehensive analysis..."):
                # Create analyzer and run analysis
                analyzer = NonAccrualAnalyzer(prior_df, current_df, sdq_df)
                results = analyzer.generate_comprehensive_analysis(apply_d04b)
                st.session_state.analysis_results = results
                st.session_state.analyzer = analyzer
                st.session_state.analysis_complete = True
                st.session_state.apply_d04b = apply_d04b
                
        # Display results only if analysis has been completed
        if st.session_state.analysis_complete and st.session_state.analysis_results:
            results = st.session_state.analysis_results
            analyzer = st.session_state.analyzer
            
            # Display results
            st.header("📊 Analysis Results")
            
            # Key Metrics
            st.subheader("Key Metrics")
            
            # Calculate percentage changes
            prior_balance = results['basic_metrics']['prior_period']['nonaccrual_balance']
            current_balance = results['basic_metrics']['current_period']['nonaccrual_balance']
            balance_change = results['basic_metrics']['changes']['balance_change']
            
            prior_count = results['basic_metrics']['prior_period']['nonaccrual_loans']
            current_count = results['basic_metrics']['current_period']['nonaccrual_loans']
            count_change = results['basic_metrics']['changes']['loan_count_change']
            
            balance_pct_change = (balance_change / prior_balance * 100) if prior_balance > 0 else 0
            count_pct_change = (count_change / prior_count * 100) if prior_count > 0 else 0
            
            # Create the 4-column layout
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Prior Period",
                    f"${prior_balance/1e9:.3f}B",
                    f"{prior_count:,} loans",
                    delta_color="off"
                )
            
            with col2:
                st.metric(
                    "Current Period",
                    f"${current_balance/1e9:.3f}B",
                    f"{current_count:,} loans",
                    delta_color="off"
                )
            
            with col3:
                st.metric(
                    "Change (Absolute)",
                    f"${abs(balance_change)/1e9:.3f}B {'↑' if balance_change > 0 else '↓'}",
                    f"{abs(count_change):,} loans {'↑' if count_change > 0 else '↓'}"
                )
            
            with col4:
                st.metric(
                    "Change (%)",
                    f"{balance_pct_change:.2f}%",
                    f"{count_pct_change:.2f}%"
                )
            
            # Movement Analysis
            st.subheader("Non-Accrual Movement Analysis")
            
            # Summary table
            st.write("**Loan Movements Summary:**")
            movements_df = pd.DataFrame({
                'Category': ['Entered Non-Accrual', 'Exited Non-Accrual', 'Remained in Non-Accrual'],
                'Count': [
                    results['movements']['entered_nonaccrual']['count'],
                    results['movements']['exited_nonaccrual']['count'],
                    results['movements']['remained_nonaccrual']['count']
                ],
                'Balance ($ billions)': [
                    results['movements']['entered_nonaccrual']['balance'] / 1e9,
                    results['movements']['exited_nonaccrual']['balance'] / 1e9,
                    results['movements']['remained_nonaccrual']['current_balance'] / 1e9
                ]
            })
            st.dataframe(movements_df, use_container_width=True)
            
            # Charts for movements
            col1, col2 = st.columns(2)
            
            with col1:
                # Count chart
                fig_count = go.Figure(data=[
                    go.Bar(
                        x=['Entered', 'Exited'],
                        y=[results['movements']['entered_nonaccrual']['count'],
                           results['movements']['exited_nonaccrual']['count']],
                        marker_color=['cadetblue', 'lightblue'],
                        text=[results['movements']['entered_nonaccrual']['count'],
                              results['movements']['exited_nonaccrual']['count']],
                        textposition='auto'
                    )
                ])
                fig_count.update_layout(
                    title="Loan Count Movement",
                    yaxis_title="Number of Loans",
                    height=350,
                    showlegend=False
                )
                st.plotly_chart(fig_count, use_container_width=True)
            
            with col2:
                # Balance chart
                fig_balance = go.Figure(data=[
                    go.Bar(
                        x=['Entered', 'Exited'],
                        y=[results['movements']['entered_nonaccrual']['balance']/1e9,
                           results['movements']['exited_nonaccrual']['balance']/1e9],
                        marker_color=['cadetblue', 'lightblue'],
                        text=[f"${results['movements']['entered_nonaccrual']['balance']/1e9:.2f}B",
                              f"${results['movements']['exited_nonaccrual']['balance']/1e9:.2f}B"],
                        textposition='auto'
                    )
                ])
                fig_balance.update_layout(
                    title="Balance Movement",
                    yaxis_title="Balance ($ Billions)",
                    height=350,
                    showlegend=False
                )
                st.plotly_chart(fig_balance, use_container_width=True)

            # Detailed Loan Tables
            st.subheader("Detailed Loan Information")

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Loans Entering Non-Accrual (Top by Balance)**")
                if 'entered_loans_df' in results and len(results['entered_loans_df']) > 0:
                    entered_details = prepare_loan_details_table(results['entered_loans_df'])
                    if not entered_details.empty:
                        # Display scrollable table with 5 visible rows
                        st.dataframe(
                            entered_details,
                            height=200,  # Approximately 5 rows
                            use_container_width=True
                        )

                        # Export button
                        csv = entered_details.to_csv(index=False)
                        st.download_button(
                            label="📥 Export Entered Loans",
                            data=csv,
                            file_name=f"entered_nonaccrual_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    else:
                        st.info("No loans entered non-accrual")
                else:
                    st.info("No loans entered non-accrual")

            with col2:
                st.write("**Loans Exiting Non-Accrual (Top by Balance)**")
                if 'exited_loans_df' in results and len(results['exited_loans_df']) > 0:
                    exited_details = prepare_loan_details_table(results['exited_loans_df'])
                    if not exited_details.empty:
                        # Display scrollable table with 5 visible rows
                        st.dataframe(
                            exited_details,
                            height=200,  # Approximately 5 rows
                            use_container_width=True
                        )

                        # Export button
                        csv = exited_details.to_csv(index=False)
                        st.download_button(
                            label="📥 Export Exited Loans",
                            data=csv,
                            file_name=f"exited_nonaccrual_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    else:
                        st.info("No loans exited non-accrual")
                else:
                    st.info("No loans exited non-accrual")

            # Vintage Analysis
            if 'vintage_composition' in results:
                st.subheader("Vintage Composition Analysis")
                vintage_df = results['vintage_composition'].reset_index()

                if not vintage_df.empty:
                    # Convert to billions for display
                    vintage_df['Balance_Prior_B'] = vintage_df['AC Aggregated Recorded Investment Ledger Balance Amount_prior'] / 1e9
                    vintage_df['Balance_Current_B'] = vintage_df['AC Aggregated Recorded Investment Ledger Balance Amount_current'] / 1e9

                    fig = px.bar(
                        vintage_df,
                        x='Origination Year',
                        y=['Balance_Prior_B', 'Balance_Current_B'],
                        title="Non-Accrual Balance by Vintage ($ Billions)",
                        barmode='group',
                        labels={'value': 'Balance ($B)', 'variable': 'Period'}
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # Other Flux Drivers
            st.subheader("Accounting Reclassifications")

            # Get balance impact for accounting reclassifications
            reclass_balance = results.get('accounting_reclassifications', {}).get('total_balance_impact', 0)
            reclass_balance_display = f"${abs(reclass_balance) / 1e6:.1f}M" if abs(reclass_balance) >= 1e6 else f"${abs(reclass_balance):,.0f}"

            info_text = f"""
            **Accounting Reclassifications**  
            Total Loans: {results.get('accounting_reclassifications', {}).get('total_reclassifications', 0)}  
            HFI→HFS: {results.get('accounting_reclassifications', {}).get('HFI_to_HFS', 0)}  
            HFS→HFI: {results.get('accounting_reclassifications', {}).get('HFS_to_HFI', 0)}  
            Balance Impact: {reclass_balance_display} {'↑' if reclass_balance > 0 else '↓' if reclass_balance < 0 else ''}
            """

            st.info(info_text)

            # SDQ/TDQ Rate Trends - Now as separate charts
            st.subheader("SDQ/TDQ Rate Trends")
            if not sdq_df.empty:
                sdq_df['Month'] = pd.to_datetime(sdq_df['Month'])

                # Add SDQ analysis summary if available
                if 'sdq_analysis' in results and results['sdq_analysis']:
                    sdq_analysis = results['sdq_analysis']

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric(
                            "Latest TDQ Rate",
                            f"{sdq_analysis['latest_tdq_rate'] * 100:.2f}%",
                            f"{sdq_analysis['tdq_change_bps']:.0f} bps"
                        )

                    with col2:
                        st.metric(
                            "Latest SDQ Rate",
                            f"{sdq_analysis['latest_sdq_rate'] * 100:.2f}%",
                            f"{sdq_analysis['sdq_change_bps']:.0f} bps"
                        )

                    with col3:
                        if 'tdq_3mo_avg' in sdq_analysis:
                            st.metric(
                                "3-Mo Avg TDQ",
                                f"{sdq_analysis['tdq_3mo_avg'] * 100:.2f}%",
                                delta_color="off"
                            )

                    with col4:
                        if 'sdq_3mo_avg' in sdq_analysis:
                            st.metric(
                                "3-Mo Avg SDQ",
                                f"{sdq_analysis['sdq_3mo_avg'] * 100:.2f}%",
                                delta_color="off"
                            )

                col1, col2 = st.columns(2)

                with col1:
                    # TDQ Rate Chart
                    fig_tdq = go.Figure()
                    fig_tdq.add_trace(go.Scatter(
                        x=sdq_df['Month'],
                        y=sdq_df['TDQ Rate'],
                        mode='lines+markers',
                        name='TDQ Rate',
                        line=dict(color='blue', width=2),
                        marker=dict(size=8)
                    ))
                    fig_tdq.update_layout(
                        title="TDQ Rate Trend",
                        xaxis_title="Month",
                        yaxis_title="Rate",
                        yaxis_tickformat='.2%',
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_tdq, use_container_width=True)

                with col2:
                    # SDQ Rate Chart
                    fig_sdq = go.Figure()
                    fig_sdq.add_trace(go.Scatter(
                        x=sdq_df['Month'],
                        y=sdq_df['SDQ Rate'],
                        mode='lines+markers',
                        name='SDQ Rate',
                        line=dict(color='red', width=2),
                        marker=dict(size=8)
                    ))
                    fig_sdq.update_layout(
                        title="SDQ Rate Trend",
                        xaxis_title="Month",
                        yaxis_title="Rate",
                        yaxis_tickformat='.2%',
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_sdq, use_container_width=True)
            
            # Export Options
            st.subheader("Export Options")
            
            col1, col2 = st.columns(2)
            
            with col1:
                export_file = create_export_file(analyzer)
                st.download_button(
                    label="📊 Download Full Excel Report",
                    data=export_file,
                    file_name=f"nonaccrual_analysis_{datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            
            with col2:
                # Summary CSV export
                summary_data = {
                    'Metric': ['Prior Period Balance', 'Current Period Balance', 'Change Amount', 'Change Percentage',
                               'Entered Count', 'Entered Balance', 'Exited Count', 'Exited Balance'],
                    'Value': [
                        prior_balance,
                        current_balance,
                        balance_change,
                        balance_pct_change,
                        results['movements']['entered_nonaccrual']['count'],
                        results['movements']['entered_nonaccrual']['balance'],
                        results['movements']['exited_nonaccrual']['count'],
                        results['movements']['exited_nonaccrual']['balance']
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                csv = summary_df.to_csv(index=False)
                st.download_button(
                    label="📄 Download Summary CSV",
                    data=csv,
                    file_name=f"nonaccrual_summary_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            # Narrative Generation
            st.header("📝 Analysis Narrative")
            
            if model_arn and st.session_state.bedrock_client:
                # Generate narrative automatically after analysis
                col1, col2 = st.columns([4, 1])
                
                with col1:
                    st.info("📋 Narrative is automatically generated based on your analysis results using AWS Bedrock")
                
                with col2:
                    # Option to regenerate if needed
                    if st.button("🔄 Regenerate", use_container_width=True):
                        st.session_state.current_analysis_hash = None
                
                # Generate or retrieve narrative
                if 'current_analysis_hash' not in st.session_state or st.session_state.current_analysis_hash != hash(str(results)):
                    with st.spinner("Generating comprehensive regulatory disclosure narrative via AWS Bedrock..."):
                        try:
                            narrative = generate_bedrock_narrative(
                                st.session_state.bedrock_client, 
                                model_arn, 
                                results, 
                                sdq_df, 
                                st.session_state.get('apply_d04b', False)
                            )
                            if "Error" not in narrative:
                                st.session_state.narrative = narrative
                                st.session_state.current_analysis_hash = hash(str(results))
                                st.success("✅ Narrative generated successfully!")
                            else:
                                st.error(f"Failed to generate narrative: {narrative}")
                                st.session_state.narrative = ""
                        except Exception as e:
                            st.error(f"Error generating narrative: {str(e)}")
                            st.session_state.narrative = ""
                
                # Display the narrative
                if st.session_state.narrative:
                    # Create tabs for different viewing options
                    tab1, tab2 = st.tabs(["📖 View Narrative", "📊 Key Points"])
                    
                    with tab1:
                        st.text_area("Regulatory Disclosure Narrative", st.session_state.narrative, height=500, key="narrative_display")
                    
                    with tab2:
                        # Extract key points from the narrative
                        lines = st.session_state.narrative.split('\n')
                        key_points = []
                        for line in lines:
                            if line.strip() and any(word in line.lower() for word in ['increase', 'decrease', 'change', 'driver', '$', 'tdq', 'sdq', 'd04b']):
                                key_points.append(line.strip())
                        
                        if key_points:
                            st.subheader("Key Points from Narrative:")
                            for point in key_points[:7]:  # Show first 7 key points
                                st.write(f"• {point}")
                    
                    st.divider()
                    
                    # Download options for narrative
                    st.subheader("Export Narrative")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.download_button(
                            label="📄 Download as Text",
                            data=st.session_state.narrative,
                            file_name=f"flux_narrative_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                            mime="text/plain",
                            use_container_width=True,
                            help="Plain text format for easy editing"
                        )
                    
                    with col2:
                        # Create a formatted RTF version
                        rtf_narrative = "{\\rtf1\\ansi\\deff0 {\\fonttbl {\\f0 Times New Roman;}}\\f0\\fs24 " + st.session_state.narrative.replace('\n', '\\par ') + "}"
                        st.download_button(
                            label="📝 Download as RTF",
                            data=rtf_narrative,
                            file_name=f"flux_narrative_{datetime.now().strftime('%Y%m%d_%H%M')}.rtf",
                            mime="application/rtf",
                            use_container_width=True,
                            help="Rich text format compatible with Word"
                        )
                    
                    with col3:
                        # Create a markdown version
                        md_narrative = f"# Non-Accrual Flux Analysis Narrative\n\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n{st.session_state.narrative}"
                        st.download_button(
                            label="📑 Download as Markdown",
                            data=md_narrative,
                            file_name=f"flux_narrative_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                            mime="text/markdown",
                            use_container_width=True,
                            help="Markdown format for documentation"
                        )
            else:
                st.error("⚠️ Bedrock client not initialized or Model ARN not provided. Please check your configuration in the sidebar.")
                st.info("""
                To use AWS Bedrock:
                1. Ensure your SageMaker instance has proper IAM permissions for Bedrock
                2. Verify the Model ARN in the sidebar configuration
                3. Check that the AWS region is correct (currently set to us-east-1)
                """)
            
            # Ad-hoc Questions Section
            st.header("💬 Ad-hoc Analysis Questions")
            
            if model_arn and st.session_state.bedrock_client:
                question = st.text_area("Ask about the analysis:", height=100)
                
                if st.button("Ask Bedrock", use_container_width=True):
                    if question:
                        with st.spinner("Getting response from AWS Bedrock..."):
                            # Prepare context for Bedrock
                            context_parts = [
                                "Based on the following non-accrual flux analysis:",
                                json.dumps(results, default=str, indent=2)[:3000],
                                "",
                                "SDQ Data:",
                                sdq_df.to_string(),
                                "",
                                f"D04b Filter Applied: {st.session_state.get('apply_d04b', False)}",
                                "",
                                f"Question: {question}"
                            ]
                            context = "\n".join(context_parts)
                            
                            try:
                                request_body = {
                                    "anthropic_version": "bedrock-2023-05-31",
                                    "max_tokens": 1000,
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": context
                                        }
                                    ]
                                }
                                
                                response = st.session_state.bedrock_client.invoke_model(
                                    modelId=model_arn,
                                    contentType='application/json',
                                    accept='application/json',
                                    body=json.dumps(request_body)
                                )
                                
                                response_body = json.loads(response['body'].read())
                                answer = response_body['content'][0]['text']
                                
                                st.session_state.claude_messages.append({
                                    'question': question,
                                    'answer': answer
                                })
                                
                            except Exception as e:
                                st.error(f"Error: {str(e)}")
                
                # Display conversation history
                if st.session_state.claude_messages:
                    st.subheader("Conversation History")
                    for msg in st.session_state.claude_messages:
                        question_preview = msg['question'][:100]
                        if len(msg['question']) > 100:
                            question_preview += "..."
                        with st.expander(f"Q: {question_preview}"):
                            st.write("**Question:**", msg['question'])
                            st.write("**Answer:**", msg['answer'])
            else:
                st.warning("Please ensure Bedrock client is initialized and Model ARN is provided in the sidebar to ask questions.")
    
    else:
        st.error("⚠️ Required data files not found in SageMaker Studio")
        st.info("""
        Please ensure the following files are present in your SageMaker Studio:
        
        1. `/home/sagemaker-user/prior.xlsx` - Prior period loan data
        2. `/home/sagemaker-user/current.xlsx` - Current period loan data
        3. `/home/sagemaker-user/sdq.xlsx` - SDQ/TDQ rate data
        
        You can upload these files to your SageMaker Studio instance using:
        - The JupyterLab file browser
        - AWS CLI: `aws s3 cp s3://your-bucket/file.xlsx /home/sagemaker-user/`
        - SCP from your local machine
        """)
        
        # Show expected data structure
        st.header("Expected Data Format")
        
        with st.expander("Loan Data File Structure"):
            st.write("""
            Expected columns in loan data files (prior.xlsx and current.xlsx):
            - Loan Identifier
            - Loan Accrual Status Type
            - Loan Fair Value Option Indicator
            - Loan Non Accrual Start Date
            - Loan Non-Accrual COVID Indicator
            - Loan Origination Date
            - Loan Consolidation Indicator
            - Loan Accounting Intent Type
            - Loan Sale Type
            - Loan Mortgage Type
            - Loan Borrower Note Rate
            - AC Aggregated Servicing UPB Ledger Balance Amount
            - AC Aggregated Recorded Investment Ledger Balance Amount
            """)
        
        with st.expander("SDQ Data File Structure"):
            st.write("""
            Expected columns in SDQ data file (sdq.xlsx):
            - Month
            - TDQ Rate
            - SDQ Rate
            """)

if __name__ == "__main__":
    main()