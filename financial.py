import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from dataclasses import dataclass
from typing import List, Dict
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Enhanced Trust + Rental Analyzer",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏠 Enhanced Trust + Rental Portfolio Analyzer")
st.markdown("**Complete financial analysis with IRR, DCR, sale scenarios, and sensitivity analysis**")

# ============= HELPER FUNCTIONS =============

def calc_monthly_payment(principal, annual_rate, years):
    """Calculate monthly mortgage payment"""
    if principal <= 0 or annual_rate <= 0:
        return 0
    monthly_rate = annual_rate / 100 / 12
    n_payments = years * 12
    payment = principal * (monthly_rate * (1 + monthly_rate)**n_payments) / \
              ((1 + monthly_rate)**n_payments - 1)
    return payment

def calc_amortization(principal, annual_rate, years):
    """Returns list of (year, principal_paid, interest_paid, ending_balance)"""
    if principal <= 0 or annual_rate <= 0:
        return [(y, 0, 0, 0) for y in range(1, years + 1)]
    
    monthly_rate = annual_rate / 100 / 12
    n_payments = years * 12
    monthly_payment = calc_monthly_payment(principal, annual_rate, years)
    
    schedule = []
    balance = principal
    
    for year in range(1, years + 1):
        year_principal = 0
        year_interest = 0
        
        for month in range(12):
            if balance <= 0:
                break
            interest = balance * monthly_rate
            principal_payment = monthly_payment - interest
            balance -= principal_payment
            balance = max(0, balance)
            
            year_principal += principal_payment
            year_interest += interest
        
        schedule.append((year, year_principal, year_interest, balance))
    
    return schedule

def calc_irr(initial_investment, annual_cashflows, final_equity):
    """Calculate IRR using Newton's method"""
    cashflows = [-initial_investment]
    cashflows.extend(annual_cashflows)
    cashflows[-1] += final_equity
    
    def npv(rate, cashflows):
        """Calculate NPV at a given rate"""
        return sum(cf / (1 + rate) ** i for i, cf in enumerate(cashflows))
    
    def npv_derivative(rate, cashflows):
        """Calculate derivative of NPV"""
        return sum(-i * cf / (1 + rate) ** (i + 1) for i, cf in enumerate(cashflows))
    
    rate = 0.1
    tolerance = 1e-6
    max_iterations = 100
    
    for _ in range(max_iterations):
        npv_val = npv(rate, cashflows)
        if abs(npv_val) < tolerance:
            return rate
        
        derivative = npv_derivative(rate, cashflows)
        if abs(derivative) < 1e-10:
            return None
        
        rate = rate - npv_val / derivative
        
        if rate < -0.99 or rate > 10:
            return None
    
    return None

def calc_trust_growth(principal, rate, years, is_taxable=False, dividend_tax=0):
    """Total return compounding with optional taxation"""
    results = []
    current_value = principal
    
    for year in range(1, years + 1):
        if is_taxable:
            # Taxable account: pay taxes on gains annually
            annual_gain = current_value * rate
            taxes_paid = annual_gain * dividend_tax
            after_tax_gain = annual_gain - taxes_paid
            current_value += after_tax_gain
        else:
            # Tax-deferred: compound without annual taxes
            current_value *= (1 + rate)
        
        results.append({
            'year': year,
            'value': current_value,
            'annual_gain': current_value - (principal * (1 + rate)**(year-1)) if year > 1 else current_value - principal,
            'cumulative_gain': current_value - principal
        })
    
    return results

@dataclass
class MarketData:
    median_price: float = 324900
    price_std: float = 58000
    median_rent: float = 1787
    rent_std: float = 393
    appreciation_mean: float = 0.0619
    appreciation_std: float = 0.035

# ============= SIDEBAR: ALL INPUTS =============

with st.sidebar:
    st.header("💰 Trust & Capital Settings")
    
    total_trust = st.number_input(
        "Total Trust Balance ($)",
        min_value=100000,
        max_value=50000000,
        value=600000,
        step=100000,
        help="Your entire trust portfolio"
    )
    
    rental_budget = st.number_input(
        "Max Investment in Rentals ($)",
        min_value=0,
        max_value=total_trust,
        value=300000,
        step=50000,
        help="Maximum amount you want to allocate to rental properties"
    )
    
    remaining_trust = total_trust - rental_budget
    
    st.info(f"Remaining in trust: **${remaining_trust:,}**")
    
    trust_return = st.slider(
        "Trust Annual Return (%)",
        min_value=2.0,
        max_value=15.0,
        value=6.0,
        step=0.25,
        help="Expected annual return on trust investments"
    )
    
    trust_type = st.radio(
        "Trust Tax Treatment",
        options=["Tax-Deferred (IRA/401k/Trust)", "Taxable Account"],
        index=0,
        help="How trust returns are taxed"
    )
    
    trust_dividend_tax = 0
    if trust_type == "Taxable Account":
        trust_dividend_tax = st.slider(
            "Annual Dividend Tax Rate (%)",
            min_value=0,
            max_value=40,
            value=20,
            step=1,
            help="Combined federal + state tax on dividends/distributions"
        )
    
    st.markdown("---")
    st.header("📅 Time Horizon")
    
    investment_years = st.number_input(
        "Investment Period (years)",
        min_value=5,
        max_value=40,
        value=30,
        step=1,
        help="How long you plan to hold the investments"
    )
    
    st.markdown("---")
    st.header("🏡 Property Acquisition Costs")
    
    st.markdown("**Property 1 (Your Specific Property)**")
    p1_price = st.number_input(
        "Purchase Price ($)",
        min_value=50000,
        max_value=2000000,
        value=295000,
        step=5000,
        key="p1_price"
    )
    
    p1_down_pct = st.slider(
        "Down Payment (%)",
        min_value=20,
        max_value=100,
        value=25,
        step=5,
        key="p1_down",
        help="Lower = more leverage"
    )
    
    p1_closing_pct = st.slider(
        "Closing Costs (% of price)",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.25,
        key="p1_closing"
    )
    
    p1_renovation = st.number_input(
        "Renovation Budget ($)",
        min_value=0,
        max_value=200000,
        value=20000,
        step=5000,
        key="p1_reno"
    )
    
    p1_reserves = st.number_input(
        "Initial Reserves ($)",
        min_value=0,
        max_value=100000,
        value=25000,
        step=5000,
        key="p1_reserves",
        help="Emergency fund for this property"
    )
    
    st.markdown("---")
    st.header("💵 Rental Income")
    
    p1_rent = st.number_input(
        "Monthly Rent ($)",
        min_value=500,
        max_value=10000,
        value=2200,
        step=50,
        key="p1_rent"
    )
    
    vacancy_rate = st.slider(
        "Vacancy Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=6.0,
        step=0.5,
        help="Expected percentage of time property is vacant"
    )
    
    rent_increase = st.slider(
        "Annual Rent Increase (%)",
        min_value=0.0,
        max_value=8.0,
        value=3.0,
        step=0.25,
        help="Expected annual rent growth"
    )
    
    st.markdown("---")
    st.header("📈 Property Appreciation")
    
    appreciation_rate = st.slider(
        "Annual Appreciation (%)",
        min_value=-2.0,
        max_value=10.0,
        value=6.19,
        step=0.25,
        help="Expected annual property value increase"
    )
    
    st.markdown("---")
    st.header("🏦 Financing Terms")
    
    mortgage_rate = st.slider(
        "Mortgage Interest Rate (%)",
        min_value=3.0,
        max_value=10.0,
        value=7.25,
        step=0.125,
        help="Annual interest rate for investment property loan"
    )
    
    loan_term = st.selectbox(
        "Loan Term (years)",
        options=[15, 20, 25, 30],
        index=3,
        help="Length of mortgage"
    )
    
    st.markdown("---")
    st.header("🏢 Operating Expenses")
    
    st.markdown("**Property Taxes**")
    prop_tax_rate = st.slider(
        "Property Tax Rate (% of value)",
        min_value=0.5,
        max_value=4.0,
        value=1.75,
        step=0.05,
        help="Annual property tax as % of property value"
    )
    
    prop_tax_increase = st.slider(
        "Annual Tax Increase (%)",
        min_value=0.0,
        max_value=8.0,
        value=4.0,
        step=0.5,
        help="Expected annual property tax escalation"
    )
    
    if prop_tax_increase > 5.0:
        st.warning("⚠️ Property tax increases above 5% annually are historically uncommon")
    
    tax_calculation_method = st.radio(
        "Tax Calculation Method",
        options=["Conservative (Original Price)", "Moderate (50% Market Tracking)", "Aggressive (Full Market Value)"],
        index=0,
        help="How property taxes track with market value appreciation"
    )
    
    st.markdown("**Insurance**")
    insurance_annual = st.number_input(
        "Annual Insurance ($)",
        min_value=500,
        max_value=10000,
        value=1500,
        step=100,
        help="Landlord insurance premium"
    )
    
    insurance_increase = st.slider(
        "Annual Insurance Increase (%)",
        min_value=0.0,
        max_value=15.0,
        value=4.0,
        step=0.5,
        help="Expected annual insurance cost escalation"
    )
    
    if insurance_increase > 6.0:
        st.warning("⚠️ Insurance increases above 6% annually are historically unusual")
    
    st.markdown("**Maintenance & Repairs**")
    maintenance_pct = st.slider(
        "Maintenance (% of rent)",
        min_value=3.0,
        max_value=12.0,
        value=5.0,
        step=0.5,
        help="Budget for regular maintenance and repairs"
    )
    
    st.markdown("**Capital Expenditures (CapEx)**")
    capex_pct = st.slider(
        "CapEx Reserve (% of rent)",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=0.5,
        help="Reserve for major items: roof, HVAC, appliances"
    )
    
    st.markdown("**Property Management**")
    use_pm = st.checkbox(
        "Use Property Manager",
        value=True,
        help="Uncheck if you'll self-manage"
    )
    
    if use_pm:
        pm_fee_pct = st.slider(
            "PM Fee (% of rent)",
            min_value=5.0,
            max_value=15.0,
            value=8.0,
            step=0.5
        )
    else:
        pm_fee_pct = 0.0
        st.info("Self-managing: $0 PM fees")
    
    st.markdown("**Other Costs**")
    
    lawn_snow_annual = st.number_input(
        "Lawn & Snow Removal ($/year)",
        min_value=0,
        max_value=5000,
        value=800,
        step=100,
        help="Annual landscaping and snow removal costs"
    )
    
    accounting_annual = st.number_input(
        "Accounting/Bookkeeping ($/year)",
        min_value=0,
        max_value=5000,
        value=500,
        step=100,
        help="Tax prep and bookkeeping"
    )
    
    legal_annual = st.number_input(
        "Legal/Attorney ($/year)",
        min_value=0,
        max_value=5000,
        value=300,
        step=100,
        help="Legal fees for leases, evictions, etc."
    )
    
    llc_annual = st.number_input(
        "LLC/Entity Fees ($/year)",
        min_value=0,
        max_value=2000,
        value=200,
        step=50,
        help="Annual LLC registration and fees"
    )
    
    other_annual = st.number_input(
        "Other Annual Costs ($/year)",
        min_value=0,
        max_value=10000,
        value=500,
        step=100,
        help="HOA, utilities if landlord-paid, etc."
    )
    
    st.markdown("---")
    st.header("💼 Tax Settings")
    
    income_tax_rate = st.slider(
        "Federal Income Tax Rate (%)",
        min_value=10,
        max_value=37,
        value=24,
        step=1,
        help="Federal tax bracket for rental income"
    )
    
    wi_state_tax_rate = st.slider(
        "Wisconsin State Tax Rate (%)",
        min_value=0.0,
        max_value=7.65,
        value=5.3,
        step=0.05,
        help="Wisconsin state income tax (0-7.65%)"
    )
    
    combined_tax_rate = income_tax_rate + wi_state_tax_rate
    st.info(f"**Combined Tax Rate: {combined_tax_rate:.2f}%**")
    
    st.markdown("---")
    st.header("🔚 Exit Strategy")
    
    model_sale = st.checkbox(
        "Model Property Sale at End",
        value=True,
        help="Calculate proceeds if selling at end of period"
    )
    
    if model_sale:
        selling_costs_pct = st.slider(
            "Selling Costs (% of sale price)",
            min_value=3.0,
            max_value=10.0,
            value=6.0,
            step=0.5,
            help="Realtor commission, closing costs, etc."
        )
        
        cap_gains_tax_rate = st.slider(
            "Capital Gains Tax Rate (%)",
            min_value=0,
            max_value=25,
            value=15,
            step=1,
            help="Long-term capital gains tax rate"
        )
    
    st.markdown("---")
    st.header("💸 Cash Flow Reinvestment")
    
    reinvest_rental_cf = st.checkbox(
        "Reinvest Rental Cash Flows",
        value=True,
        help="Compound rental cash flows at trust return rate (recommended for fair comparison)"
    )
    
    if reinvest_rental_cf:
        st.success(f"✓ Rental cash flows will compound at {trust_return}% annually")
        st.info("This creates an apples-to-apples comparison with trust compounding")
    else:
        st.warning("⚠️ Cash flows held as cash (understates rental returns vs. compounding trust)")
    
    st.markdown("---")
    st.header("⚙️ Analysis Options")
    
    n_additional_props = st.selectbox(
        "Model Additional Properties",
        options=[0, 1, 2, 3, 4],
        index=2,
        help="Generate 0-4 additional statistical properties based on market"
    )
    
    if n_additional_props > 0:
        st.info(f"Will generate {n_additional_props} properties at varied percentiles")
        
        default_down_other = st.slider(
            "Down Payment for Props 2+ (%)",
            min_value=20,
            max_value=100,
            value=25,
            step=5,
            help="Down payment for additional properties"
        )
    else:
        default_down_other = 25
    
    st.markdown("---")
    st.header("📊 Sensitivity Analysis")
    
    show_sensitivity = st.checkbox(
        "Show Sensitivity Analysis",
        value=False,
        help="Test impact of key variable changes"
    )

# ============= MAIN CALCULATIONS =============

market = MarketData()

p1_down = p1_price * (p1_down_pct / 100)
p1_closing = p1_price * (p1_closing_pct / 100)
p1_loan = p1_price - p1_down
p1_total_investment = p1_down + p1_closing + p1_renovation + p1_reserves

p1_monthly_payment = calc_monthly_payment(p1_loan, mortgage_rate, loan_term)

gross_annual_rent = p1_rent * 12
effective_rent = gross_annual_rent * (1 - vacancy_rate/100)

year1_prop_tax = p1_price * (prop_tax_rate / 100)
year1_insurance = insurance_annual
year1_maintenance = effective_rent * (maintenance_pct / 100)
year1_capex = effective_rent * (capex_pct / 100)
year1_pm = effective_rent * (pm_fee_pct / 100) if use_pm else 0
year1_other = lawn_snow_annual + accounting_annual + legal_annual + llc_annual + other_annual
year1_total_opex = year1_prop_tax + year1_insurance + year1_maintenance + year1_capex + year1_pm + year1_other

year1_noi = effective_rent - year1_total_opex

amort_year1 = calc_amortization(p1_loan, mortgage_rate, 1)[0] if p1_loan > 0 else (1, 0, 0, 0)
year1_interest = amort_year1[2]
year1_principal = amort_year1[1]
year1_debt_service = year1_interest + year1_principal

year1_dcr = year1_noi / year1_debt_service if year1_debt_service > 0 else float('inf')

depreciable_basis = p1_price * 0.85
annual_depreciation = depreciable_basis / 27.5

year1_taxable = year1_noi - year1_interest - annual_depreciation
year1_tax = year1_taxable * (combined_tax_rate / 100)

year1_cash_flow = year1_noi - year1_interest - year1_principal
year1_after_tax_cf = year1_cash_flow - year1_tax

def project_property(years, appreciation_override=None, rent_increase_override=None):
    results = []
    
    amort_schedule = calc_amortization(p1_loan, mortgage_rate, min(loan_term, years))
    
    current_value = p1_price
    current_rent = p1_rent * 12
    cumulative_cf = 0
    cumulative_depreciation = 0
    depreciable_basis = p1_price * 0.85
    
    appreciation_to_use = appreciation_override if appreciation_override is not None else appreciation_rate
    rent_growth_to_use = rent_increase_override if rent_increase_override is not None else rent_increase
    
    for year in range(1, years + 1):
        current_value *= (1 + appreciation_to_use/100)
        
        if year > 1:
            current_rent *= (1 + rent_growth_to_use/100)
        
        effective = current_rent * (1 - vacancy_rate/100)
        
        if tax_calculation_method == "Conservative (Original Price)":
            prop_tax = p1_price * (prop_tax_rate/100) * (1 + prop_tax_increase/100)**(year-1)
        elif tax_calculation_method == "Moderate (50% Market Tracking)":
            assessed_value = p1_price * (1 + appreciation_to_use/100 * 0.5)**(year-1)
            prop_tax = assessed_value * (prop_tax_rate/100) * (1 + prop_tax_increase/100)**(year-1)
        else:  # Aggressive
            prop_tax = current_value * (prop_tax_rate/100)
        
        insurance = insurance_annual * (1 + insurance_increase/100)**(year-1)
        maintenance = effective * (maintenance_pct/100)
        capex = effective * (capex_pct/100)
        pm = effective * (pm_fee_pct/100) if use_pm else 0
        other = year1_other
        
        total_opex = prop_tax + insurance + maintenance + capex + pm + other
        noi = effective - total_opex
        
        if year <= len(amort_schedule):
            _, principal_paid, interest_paid, loan_balance = amort_schedule[year-1]
        else:
            principal_paid = 0
            interest_paid = 0
            loan_balance = 0
        
        debt_service = interest_paid + principal_paid
        dcr = noi / debt_service if debt_service > 0 else float('inf')
        
        if year < 28:
            depreciation = depreciable_basis / 27.5
        elif year == 28:
            depreciation = (depreciable_basis / 27.5) * 0.5
        else:
            depreciation = 0
        
        cumulative_depreciation += depreciation
        
        taxable_income = noi - interest_paid - depreciation
        tax_owed = taxable_income * (combined_tax_rate/100)
        
        cash_flow = noi - interest_paid - principal_paid
        after_tax_cf = cash_flow - tax_owed
        cumulative_cf += after_tax_cf
        
        equity = current_value - loan_balance
        
        results.append({
            'year': year,
            'property_value': current_value,
            'loan_balance': loan_balance,
            'equity': equity,
            'gross_rent': current_rent,
            'effective_rent': effective,
            'noi': noi,
            'interest_paid': interest_paid,
            'principal_paid': principal_paid,
            'debt_service': debt_service,
            'dcr': dcr,
            'cash_flow': cash_flow,
            'taxable_income': taxable_income,
            'tax_owed': tax_owed,
            'after_tax_cf': after_tax_cf,
            'cumulative_cf': cumulative_cf,
            'depreciation': depreciation,
            'cumulative_depreciation': cumulative_depreciation,
            'prop_tax': prop_tax,
            'insurance': insurance,
            'maintenance': maintenance,
            'capex': capex
        })
    
    return results

p1_projection = project_property(investment_years)
p1_final = p1_projection[-1]

# Calculate sale scenario
if model_sale:
    sale_price = p1_final['property_value']
    selling_costs = sale_price * (selling_costs_pct / 100)
    loan_payoff = p1_final['loan_balance']
    
    capital_gain = sale_price - p1_price
    
    # Calculate separate federal and WI capital gains taxes
    federal_cap_gains_tax = capital_gain * (cap_gains_tax_rate / 100)
    wi_cap_gains_tax = capital_gain * (wi_state_tax_rate / 100)
    total_cap_gains_tax = federal_cap_gains_tax + wi_cap_gains_tax
    
    # Calculate separate federal and WI depreciation recapture
    federal_depreciation_recapture = p1_final['cumulative_depreciation'] * 0.25
    wi_depreciation_recapture = p1_final['cumulative_depreciation'] * (wi_state_tax_rate / 100)
    total_depreciation_recapture = federal_depreciation_recapture + wi_depreciation_recapture
    
    total_taxes_at_sale = total_cap_gains_tax + total_depreciation_recapture
    
    net_sale_proceeds = sale_price - selling_costs - loan_payoff - total_taxes_at_sale
    
    p1_total_return_with_sale = net_sale_proceeds + p1_final['cumulative_cf'] - p1_total_investment
else:
    p1_total_return_with_sale = p1_final['equity'] + p1_final['cumulative_cf'] - p1_total_investment

annual_cfs = [p['after_tax_cf'] for p in p1_projection]
if model_sale:
    p1_irr = calc_irr(p1_total_investment, annual_cfs, net_sale_proceeds)
else:
    p1_irr = calc_irr(p1_total_investment, annual_cfs, p1_final['equity'])

p1_roi = (p1_total_return_with_sale / p1_total_investment * 100) if p1_total_investment > 0 else 0

# Trust baseline
is_trust_taxable = trust_type == "Taxable Account"
trust_div_tax = trust_dividend_tax / 100 if is_trust_taxable else 0

trust_baseline = calc_trust_growth(total_trust, trust_return/100, investment_years, is_trust_taxable, trust_div_tax)
trust_baseline_final = trust_baseline[-1]['value']
trust_baseline_return = trust_baseline_final - total_trust

def project_statistical_property(price, monthly_rent, down_pct, appreciation, years):
    results = []
    loan = price * (1 - down_pct)
    monthly_payment = calc_monthly_payment(loan, mortgage_rate, loan_term)
    
    amort_schedule = calc_amortization(loan, mortgage_rate, min(loan_term, years))
    
    current_value = price
    current_rent = monthly_rent * 12
    cumulative_cf = 0
    depreciable_basis = price * 0.85
    
    for year in range(1, years + 1):
        current_value *= (1 + appreciation)
        
        if year > 1:
            current_rent *= (1 + rent_increase/100)
        
        effective = current_rent * (1 - vacancy_rate/100)
        
        if tax_calculation_method == "Conservative (Original Price)":
            prop_tax = price * (prop_tax_rate/100) * (1 + prop_tax_increase/100)**(year-1)
        elif tax_calculation_method == "Moderate (50% Market Tracking)":
            assessed_value = price * (1 + appreciation * 0.5)**(year-1)
            prop_tax = assessed_value * (prop_tax_rate/100) * (1 + prop_tax_increase/100)**(year-1)
        else:
            prop_tax = current_value * (prop_tax_rate/100)
        
        insurance = insurance_annual * (1 + insurance_increase/100)**(year-1)
        maintenance = effective * (maintenance_pct/100)
        capex = effective * (capex_pct/100)
        pm = effective * (pm_fee_pct/100) if use_pm else 0
        other = lawn_snow_annual + accounting_annual + legal_annual + llc_annual + other_annual
        
        total_opex = prop_tax + insurance + maintenance + capex + pm + other
        noi = effective - total_opex
        
        if year <= len(amort_schedule):
            _, principal_paid, interest_paid, loan_balance = amort_schedule[year-1]
        else:
            principal_paid = 0
            interest_paid = 0
            loan_balance = 0
        
        if year < 28:
            depreciation = depreciable_basis / 27.5
        elif year == 28:
            depreciation = (depreciable_basis / 27.5) * 0.5
        else:
            depreciation = 0
        
        taxable_income = noi - interest_paid - depreciation
        tax_owed = taxable_income * (combined_tax_rate/100)
        
        after_tax_cf = noi - interest_paid - principal_paid - tax_owed
        cumulative_cf += after_tax_cf
        
        equity = current_value - loan_balance
        
        results.append({
            'year': year,
            'property_value': current_value,
            'loan_balance': loan_balance,
            'equity': equity,
            'gross_rent': current_rent,
            'after_tax_cf': after_tax_cf,
            'cumulative_cf': cumulative_cf
        })
    
    return results

all_properties = []
all_projections = []
all_investments = []

all_properties.append({
    'name': 'Property 1 (Your Property)',
    'price': p1_price,
    'rent': p1_rent * 12,
    'down_pct': p1_down_pct / 100,
    'investment': p1_total_investment
})
all_projections.append(p1_projection)
all_investments.append(p1_total_investment)

if n_additional_props > 0:
    percentiles = [0.20, 0.40, 0.60, 0.80]
    
    for i in range(n_additional_props):
        pct = percentiles[i] if i < len(percentiles) else 0.50
        
        prop_price = stats.norm.ppf(pct, market.median_price, market.price_std)
        prop_price = max(150000, prop_price)
        
        prop_rent_monthly = stats.norm.ppf(pct, market.median_rent, market.rent_std)
        prop_rent_monthly = max(800, prop_rent_monthly)
        
        prop_appreciation = market.appreciation_mean + (pct - 0.5) * market.appreciation_std * 2
        prop_appreciation = np.clip(prop_appreciation, -0.02, 0.10)
        
        prop_down = prop_price * (default_down_other / 100)
        prop_closing = prop_price * 0.03
        prop_reno = 15000 if pct < 0.4 else 10000
        prop_reserves = 20000
        prop_investment = prop_down + prop_closing + prop_reno + prop_reserves
        
        all_properties.append({
            'name': f'Property {i+2} ({int(pct*100)}th percentile)',
            'price': prop_price,
            'rent': prop_rent_monthly * 12,
            'down_pct': default_down_other / 100,
            'investment': prop_investment,
            'appreciation': prop_appreciation
        })
        all_investments.append(prop_investment)
        
        prop_proj = project_statistical_property(
            price=prop_price,
            monthly_rent=prop_rent_monthly,
            down_pct=default_down_other / 100,
            appreciation=prop_appreciation,
            years=investment_years
        )
        all_projections.append(prop_proj)

scenarios = []

scenarios.append({
    'name': 'Scenario 1: 100% Trust',
    'n_properties': 0,
    'rental_investment': 0,
    'trust_balance': total_trust,
    'final_value': trust_baseline_final,
    'total_return': trust_baseline_return,
    'roi': (trust_baseline_return / total_trust * 100),
    'irr': trust_return / 100
})

for n_props in range(1, min(len(all_properties) + 1, 6)):
    total_rental_inv = sum(all_investments[:n_props])
    
    if total_rental_inv > rental_budget:
        continue
    
    remaining = total_trust - total_rental_inv
    
    rental_equity = sum([proj[-1]['equity'] for proj in all_projections[:n_props]])
    rental_cumulative_cf = sum([proj[-1]['cumulative_cf'] for proj in all_projections[:n_props]])
    
    if reinvest_rental_cf:
        compounded_cf = 0
        for proj in all_projections[:n_props]:
            for year_data in proj:
                year = year_data['year']
                annual_cf = year_data['after_tax_cf']
                years_to_compound = investment_years - year
                compounded_cf += annual_cf * (1 + trust_return/100) ** years_to_compound
        
        rental_cf_value = compounded_cf
    else:
        rental_cf_value = rental_cumulative_cf
    
    total_rental_return = rental_equity + rental_cf_value - total_rental_inv
    
    remaining_growth = calc_trust_growth(remaining, trust_return/100, investment_years, is_trust_taxable, trust_div_tax)
    remaining_final = remaining_growth[-1]['value']
    remaining_return = remaining_final - remaining
    
    combined_final = rental_equity + remaining_final + rental_cf_value
    combined_return = total_rental_return + remaining_return
    advantage = combined_return - trust_baseline_return
    
    if n_props == 1 and p1_irr:
        scenario_irr = (p1_irr * total_rental_inv + trust_return/100 * remaining) / total_trust
    else:
        scenario_irr = None
    
    scenarios.append({
        'name': f'Scenario {n_props+1}: {n_props} {"Property" if n_props==1 else "Properties"} + Trust',
        'n_properties': n_props,
        'rental_investment': total_rental_inv,
        'trust_balance': remaining,
        'rental_equity': rental_equity,
        'rental_cf_value': rental_cf_value,
        'trust_final': remaining_final,
        'final_value': combined_final,
        'total_return': combined_return,
        'roi': (combined_return / total_trust * 100),
        'advantage': advantage,
        'irr': scenario_irr,
        'cf_compounded': reinvest_rental_cf
    })

best_scenario = max(scenarios, key=lambda x: x['total_return'])

if show_sensitivity:
    sensitivity_results = []
    
    for delta in [-2, -1, 0, 1, 2]:
        proj = project_property(investment_years, appreciation_override=appreciation_rate + delta)
        final = proj[-1]
        total_ret = final['equity'] + final['cumulative_cf'] - p1_total_investment
        sensitivity_results.append({
            'variable': f'Appreciation {appreciation_rate + delta:.1f}%',
            'total_return': total_ret,
            'change': delta
        })
    
    for delta in [-1, 0, 1]:
        proj = project_property(investment_years, rent_increase_override=rent_increase + delta)
        final = proj[-1]
        total_ret = final['equity'] + final['cumulative_cf'] - p1_total_investment
        sensitivity_results.append({
            'variable': f'Rent Growth {rent_increase + delta:.1f}%',
            'total_return': total_ret,
            'change': delta
        })

# ============= DISPLAY RESULTS =============

st.markdown("---")
st.header("📊 Your Investment Comparison")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Trust", f"${total_trust:,}")
with col2:
    st.metric("To Rentals", f"${rental_budget:,}")
with col3:
    st.metric("Stays in Trust", f"${remaining_trust:,}")

st.info(f"""
**Tax Method:** {tax_calculation_method} | **Sale Model:** {'Enabled' if model_sale else 'Hold Only'}  
**Trust Type:** {trust_type} | **CF Reinvestment:** {'Yes' if reinvest_rental_cf else 'No (cash)'}  
**Combined Tax Rate:** {combined_tax_rate:.2f}% (Federal {income_tax_rate}% + WI {wi_state_tax_rate}%)
""")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💰 All Scenarios",
    "📋 Property 1 Details",
    "🏘️ All Properties",
    "📈 Projections",
    "🎯 Sensitivity",
    "📑 Export"
])

with tab1:
    st.header("💰 Scenario Comparison")
    
    st.info(f"""
    **Comparing {len(scenarios)} scenarios** over {investment_years} years
    - Scenario 1: Keep all ${total_trust:,} in trust
    - Scenarios 2+: Invest in 1-{len(all_properties)} properties + remainder in trust
    """)
    
    for i, scenario in enumerate(scenarios):
        is_best = scenario['name'] == best_scenario['name']
        
        if is_best:
            st.success(f"### 🏆 {scenario['name']} - WINNER!")
        else:
            st.subheader(scenario['name'])
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        col1.metric("Properties", scenario['n_properties'])
        col2.metric("Rental Inv.", f"${scenario['rental_investment']:,.0f}")
        col3.metric("Trust Balance", f"${scenario['trust_balance']:,.0f}")
        col4.metric(f"Year {investment_years} Value", f"${scenario['final_value']:,.0f}")
        col5.metric("Total ROI", f"{scenario['roi']:.1f}%")
        
        if scenario['irr']:
            col6.metric("IRR", f"{scenario['irr']*100:.2f}%")
        else:
            col6.metric("IRR", "N/A")
        
        if is_best and scenario['n_properties'] > 0:
            pct_improvement = (scenario['advantage'] / trust_baseline_return * 100)
            st.success(f"""
            💡 **Generates ${scenario['advantage']:,.0f} MORE than 100% trust ({pct_improvement:.1f}% improvement)**
            """)
        
        st.markdown("---")
    
    st.subheader("📊 Visual Comparison")
    
    fig = go.Figure()
    
    scenario_names = [s['name'].replace('Scenario ', 'S') for s in scenarios]
    
    fig.add_trace(go.Bar(
        name='Total Return',
        x=scenario_names,
        y=[s['total_return'] for s in scenarios],
        marker_color=['lightblue' if s['n_properties']==0 else 'lightgreen' for s in scenarios],
        text=[f"${s['total_return']:,.0f}" for s in scenarios],
        textposition='outside'
    ))
    
    winner_idx = scenarios.index(best_scenario)
    
    fig.update_layout(
        title=f'{investment_years}-Year Total Returns by Scenario',
        xaxis_title='Scenario',
        yaxis_title='Total Return ($)',
        height=500,
        showlegend=False
    )
    
    fig.add_annotation(
        x=winner_idx,
        y=best_scenario['total_return'],
        text="🏆 Winner",
        showarrow=True,
        arrowhead=2,
        arrowcolor="green",
        font=dict(size=14, color="green")
    )
    
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("📋 Property 1 Detailed Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Acquisition Costs")
        costs_df = pd.DataFrame({
            'Item': ['Purchase Price', 'Down Payment', 'Loan Amount', 'Closing Costs', 
                    'Renovation', 'Reserves', 'TOTAL INVESTED'],
            'Amount': [
                f"${p1_price:,}",
                f"${p1_down:,.0f}",
                f"${p1_loan:,.0f}",
                f"${p1_closing:,.0f}",
                f"${p1_renovation:,}",
                f"${p1_reserves:,}",
                f"${p1_total_investment:,.0f}"
            ]
        })
        st.dataframe(costs_df, hide_index=True, use_container_width=True)
    
    with col2:
        st.subheader("Year 1 Cash Flow")
        cf_df = pd.DataFrame({
            'Item': ['Gross Rent', 'Vacancy Loss', 'Effective Rent', '', 
                    'Property Tax', 'Insurance', 'Maintenance', 'CapEx Reserve',
                    'Property Management' if use_pm else 'PM (Self-Managing)',
                    'Other Costs', 'Total OpEx', '', 'NOI', 'Interest', 'Principal',
                    'Taxable Income', 'Tax Owed/Benefit', 'After-Tax CF'],
            'Amount': [
                f"${gross_annual_rent:,.0f}",
                f"-${gross_annual_rent - effective_rent:,.0f}",
                f"${effective_rent:,.0f}",
                '',
                f"-${year1_prop_tax:,.0f}",
                f"-${year1_insurance:,.0f}",
                f"-${year1_maintenance:,.0f}",
                f"-${year1_capex:,.0f}",
                f"-${year1_pm:,.0f}" if use_pm else "$0",
                f"-${year1_other:,.0f}",
                f"-${year1_total_opex:,.0f}",
                '',
                f"${year1_noi:,.0f}",
                f"-${year1_interest:,.0f}",
                f"-${year1_principal:,.0f}",
                f"${year1_taxable:,.0f}",
                f"-${year1_tax:,.0f}" if year1_tax > 0 else f"+${-year1_tax:,.0f}",
                f"${year1_after_tax_cf:,.0f}"
            ]
        })
        st.dataframe(cf_df, hide_index=True, use_container_width=True)
    
    st.markdown("---")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("CoC Return", 
                f"{(year1_after_tax_cf/p1_total_investment*100):.2f}%",
                help="Year 1 after-tax CF / investment")
    col2.metric("Cap Rate",
                f"{(year1_noi/p1_price*100):.2f}%",
                help="NOI / Purchase Price")
    col3.metric("DCR",
                f"{year1_dcr:.2f}",
                help="Debt Coverage Ratio (NOI/Debt Service)")
    col4.metric("Total ROI",
                f"{p1_roi:.1f}%",
                help=f"{investment_years}-year total return")
    if p1_irr:
        col5.metric("IRR",
                    f"{p1_irr*100:.2f}%",
                    help="Internal Rate of Return (annualized)")
    else:
        col5.metric("IRR", "N/A")
    
    if year1_dcr < 1.0:
        st.error(f"⚠️ DCR below 1.0 ({year1_dcr:.2f}): Property doesn't cover debt service!")
    elif year1_dcr < 1.25:
        st.warning(f"⚠️ DCR {year1_dcr:.2f}: Tight coverage. Most lenders require 1.25+")
    else:
        st.success(f"✓ DCR {year1_dcr:.2f}: Strong debt coverage")
    
    if model_sale:
        st.markdown("---")
        st.subheader(f"Exit Analysis (Year {investment_years} Sale)")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Sale Price", f"${sale_price:,.0f}")
        col2.metric("Selling Costs", f"${selling_costs:,.0f}")
        col3.metric("Loan Payoff", f"${loan_payoff:,.0f}")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Federal Cap Gains Tax", f"${federal_cap_gains_tax:,.0f}")
        col2.metric("WI Cap Gains Tax", f"${wi_cap_gains_tax:,.0f}")
        col3.metric("Total Cap Gains Tax", f"${total_cap_gains_tax:,.0f}")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Federal Deprec. Recapture", f"${federal_depreciation_recapture:,.0f}")
        col2.metric("WI Deprec. Recapture", f"${wi_depreciation_recapture:,.0f}")
        col3.metric("Net Proceeds", f"${net_sale_proceeds:,.0f}")
        
        st.info(f"**Total Return with Sale:** ${p1_total_return_with_sale:,.0f} ({p1_roi:.1f}% ROI)")
        st.caption("*Wisconsin taxes capital gains as ordinary income at state income tax rate*")
    else:
        st.info(f"**Total Return (Hold):** ${p1_total_return_with_sale:,.0f} ({p1_roi:.1f}% ROI)\n\n*Enable 'Model Property Sale at End' in sidebar to see exit proceeds*")

with tab3:
    st.header("🏘️ All Properties Overview")
    
    if len(all_properties) == 1:
        st.info("Set 'Model Additional Properties' to 1-4 in sidebar to analyze multiple properties")
    else:
        st.success(f"Analyzing {len(all_properties)} properties total")
        
        props_data = []
        for i, prop in enumerate(all_properties):
            final = all_projections[i][-1]
            props_data.append({
                'Property': prop['name'],
                'Purchase Price': f"${prop['price']:,.0f}",
                'Annual Rent': f"${prop['rent']:,.0f}",
                'Down Payment': f"{prop['down_pct']*100:.0f}%",
                'Total Investment': f"${prop['investment']:,.0f}",
                f'Year {investment_years} Value': f"${final['property_value']:,.0f}",
                f'Year {investment_years} Equity': f"${final['equity']:,.0f}",
                'Total Return': f"${final['equity'] + final['cumulative_cf'] - prop['investment']:,.0f}"
            })
        
        props_df = pd.DataFrame(props_data)
        st.dataframe(props_df, hide_index=True, use_container_width=True)
        
        st.subheader("Combined Portfolio Equity Growth")
        
        fig = go.Figure()
        
        colors = ['blue', 'green', 'red', 'orange', 'purple']
        for i, prop in enumerate(all_properties):
            proj = all_projections[i]
            years = [p['year'] for p in proj]
            equity = [p['equity'] for p in proj]
            
            fig.add_trace(go.Scatter(
                x=years,
                y=equity,
                name=prop['name'],
                mode='lines',
                line=dict(width=2, color=colors[i % len(colors)]),
                stackgroup='one'
            ))
        
        fig.update_layout(
            title='Stacked Equity Growth Across All Properties',
            xaxis_title='Year',
            yaxis_title='Total Equity ($)',
            height=500,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("📈 Year-by-Year Projections")
    
    proj_df = pd.DataFrame(p1_projection)
    
    display_proj = proj_df[['year', 'property_value', 'equity', 'gross_rent', 
                             'noi', 'dcr', 'after_tax_cf', 'cumulative_cf']].copy()
    display_proj.columns = ['Year', 'Property Value', 'Equity', 'Gross Rent', 
                           'NOI', 'DCR', 'After-Tax CF', 'Cumulative CF']
    
    for col in ['Property Value', 'Equity', 'Gross Rent', 'NOI', 'After-Tax CF', 'Cumulative CF']:
        display_proj[col] = display_proj[col].apply(lambda x: f"${x:,.0f}")
    
    display_proj['DCR'] = proj_df['dcr'].apply(lambda x: f"{x:.2f}")
    
    st.dataframe(display_proj, hide_index=True, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=proj_df['year'],
            y=proj_df['property_value'],
            name='Property Value',
            mode='lines',
            line=dict(color='blue', width=2)
        ))
        fig1.add_trace(go.Scatter(
            x=proj_df['year'],
            y=proj_df['loan_balance'],
            name='Loan Balance',
            mode='lines',
            line=dict(color='red', width=2)
        ))
        fig1.add_trace(go.Scatter(
            x=proj_df['year'],
            y=proj_df['equity'],
            name='Your Equity',
            mode='lines',
            fill='tonexty',
            line=dict(color='green', width=2)
        ))
        fig1.update_layout(
            title='Property Value & Equity Growth',
            xaxis_title='Year',
            yaxis_title='Value ($)',
            height=400
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=proj_df['year'],
            y=proj_df['dcr'],
            name='Debt Coverage Ratio',
            mode='lines+markers',
            line=dict(color='purple', width=2)
        ))
        fig2.add_hline(y=1.0, line_dash="dash", line_color="red", 
                      annotation_text="Break-even (1.0)")
        fig2.add_hline(y=1.25, line_dash="dash", line_color="orange",
                      annotation_text="Lender minimum (1.25)")
        fig2.update_layout(
            title='Debt Coverage Ratio Over Time',
            xaxis_title='Year',
            yaxis_title='DCR',
            height=400
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    st.subheader("Cash Flow Analysis")
    
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=proj_df['year'],
        y=proj_df['after_tax_cf'],
        name='Annual After-Tax Cash Flow',
        marker_color='lightgreen'
    ))
    fig3.add_trace(go.Scatter(
        x=proj_df['year'],
        y=proj_df['cumulative_cf'],
        name='Cumulative Cash Flow',
        mode='lines',
        line=dict(color='darkgreen', width=3),
        yaxis='y2'
    ))
    fig3.update_layout(
        title='Cash Flow Over Time',
        xaxis_title='Year',
        yaxis_title='Annual CF ($)',
        yaxis2=dict(title='Cumulative CF ($)', overlaying='y', side='right'),
        height=400
    )
    st.plotly_chart(fig3, use_container_width=True)

with tab5:
    st.header("🎯 Sensitivity Analysis")
    
    if show_sensitivity:
        st.info("Testing how Property 1 returns change with different assumptions")
        
        sens_df = pd.DataFrame(sensitivity_results)
        
        fig = go.Figure()
        
        appreciation_data = sens_df[sens_df['variable'].str.contains('Appreciation')]
        rent_data = sens_df[sens_df['variable'].str.contains('Rent')]
        
        fig.add_trace(go.Bar(
            name='Appreciation Scenarios',
            x=appreciation_data['variable'],
            y=appreciation_data['total_return'],
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            name='Rent Growth Scenarios',
            x=rent_data['variable'],
            y=rent_data['total_return'],
            marker_color='lightgreen'
        ))
        
        fig.update_layout(
            title='Total Return Sensitivity to Key Variables',
            xaxis_title='Scenario',
            yaxis_title='Total Return ($)',
            height=500,
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Detailed Results")
        display_sens = sens_df.copy()
        display_sens['total_return'] = display_sens['total_return'].apply(lambda x: f"${x:,.0f}")
        st.dataframe(display_sens, hide_index=True, use_container_width=True)
        
        best_case = sens_df.loc[sens_df['total_return'].idxmax()]
        worst_case = sens_df.loc[sens_df['total_return'].idxmin()]
        
        col1, col2, col3 = st.columns(3)
        col1.metric(f"Best Case\n{best_case['variable']}", f"${best_case['total_return']:,.0f}")
        col2.metric("Base Case", f"${p1_total_return_with_sale:,.0f}")
        col3.metric(f"Worst Case\n{worst_case['variable']}", f"${worst_case['total_return']:,.0f}")
        
        range_dollars = best_case['total_return'] - worst_case['total_return']
        st.warning(f"⚠️ Range of outcomes: ${range_dollars:,.0f} - ensure you're comfortable with downside scenarios")
        
    else:
        st.info("Enable 'Show Sensitivity Analysis' in the sidebar to test how results change with different assumptions")

with tab6:
    st.header("📑 Export Results")
    
    report = f"""
ENHANCED TRUST + RENTAL PROPERTY ANALYSIS (WISCONSIN)
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

═══════════════════════════════════════════════════════════
ANALYSIS CONFIGURATION
═══════════════════════════════════════════════════════════
Property Tax Method:     {tax_calculation_method}
Insurance Growth:        {insurance_increase}% annually
Sale Modeling:           {'Enabled' if model_sale else 'Hold Only'}
Trust Tax Treatment:     {trust_type}
Cash Flow Reinvestment:  {'Yes - compounded at ' + str(trust_return) + '%' if reinvest_rental_cf else 'No - held as cash'}
Depreciation:            27.5 year straight-line
Federal Tax Rate:        {income_tax_rate}%
Wisconsin State Tax:     {wi_state_tax_rate}%
Combined Tax Rate:       {combined_tax_rate:.2f}%
Investment Horizon:      {investment_years} years

═══════════════════════════════════════════════════════════
PROPERTY 1 KEY METRICS
═══════════════════════════════════════════════════════════
Purchase Price:                 ${p1_price:,}
Total Investment:               ${p1_total_investment:,.0f}
Year 1 Cash-on-Cash:            {(year1_after_tax_cf/p1_total_investment*100):.2f}%
Year 1 Cap Rate:                {(year1_noi/p1_price*100):.2f}%
Year 1 DCR:                     {year1_dcr:.2f}
Total ROI ({investment_years} years):       {p1_roi:.1f}%
IRR:                            {f"{p1_irr*100:.2f}%" if p1_irr else "N/A"}

"""

    if model_sale:
        report += f"""
═══════════════════════════════════════════════════════════
EXIT ANALYSIS (YEAR {investment_years} SALE) - WISCONSIN TAXES
═══════════════════════════════════════════════════════════
Sale Price:                     ${sale_price:,.0f}
Selling Costs ({selling_costs_pct}%):          ${selling_costs:,.0f}
Loan Payoff:                    ${loan_payoff:,.0f}
Federal Cap Gains Tax ({cap_gains_tax_rate}%):     ${federal_cap_gains_tax:,.0f}
WI Cap Gains Tax ({wi_state_tax_rate}%):          ${wi_cap_gains_tax:,.0f}
Total Capital Gains Tax:        ${total_cap_gains_tax:,.0f}
Federal Deprec Recapture (25%): ${federal_depreciation_recapture:,.0f}
WI Deprec Recapture ({wi_state_tax_rate}%):       ${wi_depreciation_recapture:,.0f}
Total Depreciation Recapture:   ${total_depreciation_recapture:,.0f}
Net Sale Proceeds:              ${net_sale_proceeds:,.0f}

Note: Wisconsin taxes capital gains as ordinary income at state income tax rate.

"""

    report += f"""
═══════════════════════════════════════════════════════════
SCENARIO COMPARISON
═══════════════════════════════════════════════════════════

"""
    
    for scenario in scenarios:
        report += f"{scenario['name']}\n"
        report += f"  Properties:                  {scenario['n_properties']}\n"
        report += f"  Rental Investment:           ${scenario['rental_investment']:,}\n"
        report += f"  Trust Balance:               ${scenario['trust_balance']:,}\n"
        report += f"  Final Value:                 ${scenario['final_value']:,.0f}\n"
        report += f"  Total Return:                ${scenario['total_return']:,.0f}\n"
        report += f"  ROI:                         {scenario['roi']:.1f}%\n"
        if scenario['irr']:
            report += f"  IRR:                         {scenario['irr']*100:.2f}%\n"
        if scenario['n_properties'] > 0:
            report += f"  Advantage vs Trust:          ${scenario['advantage']:,.0f}\n"
        report += "\n"
    
    report += f"""
═══════════════════════════════════════════════════════════
RECOMMENDATION: {best_scenario['name']}
═══════════════════════════════════════════════════════════
"""
    
    if best_scenario['n_properties'] > 0:
        pct_improvement = (best_scenario['advantage'] / trust_baseline_return * 100)
        report += f"""
✓ INVEST IN RENTAL PROPERTIES

Investing in {best_scenario['n_properties']} rental {"property" if best_scenario['n_properties'] == 1 else "properties"}
generates an additional ${best_scenario['advantage']:,.0f} over {investment_years} years
({pct_improvement:.1f}% improvement vs. 100% trust allocation).
"""
    else:
        report += """
✓ KEEP 100% IN TRUST

Based on your inputs, keeping 100% in trust generates better returns.
"""
    
    report += f"""

═══════════════════════════════════════════════════════════
ENHANCED FEATURES IN THIS ANALYSIS
═══════════════════════════════════════════════════════════
✓ IRR (Internal Rate of Return) - Annualized return accounting for timing
✓ DCR (Debt Coverage Ratio) - Measures ability to service debt
✓ Sale scenario modeling - Net proceeds after all costs and taxes
✓ Wisconsin state taxes - Combined federal + state tax calculations
✓ Cash flow reinvestment - {'Compounded at trust rate' if reinvest_rental_cf else 'Held as cash (conservative)'}
✓ Trust tax treatment - {trust_type}
✓ Separate CapEx budgeting - Distinguished from regular maintenance
✓ Proper amortization - Accurate principal/interest breakdown
✓ Tax-accurate cash flows - Depreciation, interest deductions, tax owed
✓ Sensitivity analysis - Test impact of variable changes
✓ Fixed property tax modeling - Aggressive mode tracks market value only

═══════════════════════════════════════════════════════════
COMPARISON METHODOLOGY
═══════════════════════════════════════════════════════════
This analysis provides a fair comparison between trust and rental investments:

Trust Investment:
- {'Tax-deferred compounding' if not is_trust_taxable else f'Taxable account with {trust_dividend_tax}% annual tax on gains'}
- Returns compound annually at {trust_return}%
- No management complexity or time required

Rental Investment:
- Property equity growth through appreciation and principal paydown
- Annual cash flows {'compounded at trust rate' if reinvest_rental_cf else 'held as cash'}
- Combined federal ({income_tax_rate}%) + Wisconsin ({wi_state_tax_rate}%) = {combined_tax_rate:.2f}% tax rate
- Requires active management or PM fees

{'NOTE: Rental cash flows are COMPOUNDED at the trust return rate, creating an apples-to-apples comparison where both investments benefit from compounding growth.' if reinvest_rental_cf else 'WARNING: Rental cash flows are held as CASH and not reinvested. This conservative approach understates rental returns compared to the compounding trust. Consider enabling cash flow reinvestment for a fair comparison.'}

═══════════════════════════════════════════════════════════
DISCLAIMERS
═══════════════════════════════════════════════════════════
- Projections assume consistent market conditions
- Actual results will vary due to market fluctuations
- Consult with Wisconsin tax advisor before investing
- Real estate requires active management or PM fees
- Wisconsin specific: State taxes capital gains as ordinary income
- Past performance does not guarantee future results

Generated with Enhanced Trust + Rental Portfolio Analyzer
═══════════════════════════════════════════════════════════
"""
    
    st.download_button(
        label="📥 Download Full Report (TXT)",
        data=report,
        file_name=f"enhanced_rental_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
        mime="text/plain"
    )
    
    csv_data = proj_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Projections (CSV)",
        data=csv_data,
        file_name=f"rental_projections_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    st.success("""
    **✓ Enhanced Analysis Features (Wisconsin-Specific):**
    - IRR calculation for annualized return comparison
    - DCR (Debt Coverage Ratio) for lender requirements
    - Complete sale scenario with federal + Wisconsin state taxes
    - Cash flow reinvestment option for fair comparison
    - Trust tax treatment: tax-deferred vs taxable accounts
    - Separate CapEx tracking for major expenses
    - Sensitivity analysis to test key assumptions
    - Fixed property tax modeling (no double-compounding in aggressive mode)
    - Combined federal + Wisconsin state tax rates (capital gains taxed as ordinary income in WI)
    """)

st.markdown("---")
st.caption(f"Wisconsin-specific analysis generated {datetime.now().strftime('%B %d, %Y at %I:%M %p')} | Industry-standard financial modeling with cash flow reinvestment")