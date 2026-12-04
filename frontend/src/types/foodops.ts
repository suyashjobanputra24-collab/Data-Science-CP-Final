export type EnvMode = 'KITCHEN' | 'ENTERPRISE';

export type NavSection =
  | 'overview'
  | 'orders'
  | 'live'
  | 'predictions'
  | 'risk'
  | 'forecasting'
  | 'kitchen'
  | 'network'
  | 'customers'
  | 'outlets'
  | 'simulator'
  | 'assistant'
  | 'reports'
  | 'integrations'
  | 'settings';

export interface AuthUser {
  id: number;
  email: string;
  full_name: string;
  role: 'super_admin' | 'org_admin' | 'ops_manager' | 'kitchen_manager' | 'analyst';
  organization_id: number;
  organization_name: string;
  organization_slug: string;
  environment_mode: string;
  outlet_id: number | null;
}

export interface OrderRecord {
  id: number;
  order_id: string;
  outlet_id: number | null;
  outlet_name: string;
  customer_id: string | null;
  courier_id: string | null;
  zone_name: string | null;
  order_status: string;
  order_date: string | null;
  distance_km: number;
  preparation_time_min: number;
  traffic: string;
  weather: string;
  hour: number;
  number_of_items: number;
  order_value: number;
  restaurant_rating: number;
  courier_rating: number;
  estimated_delivery_min: number;
  actual_delivery_min: number | null;
  customer_rating: number | null;
  satisfaction: string | null;
  predicted_prep_min: number | null;
  predicted_delivery_min: number | null;
  conformal_lower_min: number | null;
  conformal_upper_min: number | null;
  delay_probability: number | null;
  dissatisfaction_probability: number | null;
  priority_risk_score: number | null;
  risk_category: string | null;
  recommended_action: string | null;
  is_anomaly: boolean;
  anomaly_score: number;
  anomaly_reason: string | null;
  intervention_status: string;
  data_source: string;
}

export interface StructuredRecommendation {
  code: string;
  identified_problem: string;
  supporting_evidence: string;
  suggested_action: string;
  expected_impact: string;
  priority_level: 'CRITICAL' | 'HIGH' | 'MODERATE' | 'LOW';
  requires_human_approval: boolean;
}

export interface ShapExplanation {
  method: string;
  delivery_base_min: number;
  delivery_contributions: Array<{
    feature: string;
    label: string;
    impact_min: number;
    direction: string;
  }>;
  dissatisfaction_base_prob: number;
  dissatisfaction_contributions: Array<{
    feature: string;
    label: string;
    impact_risk: number;
    direction: string;
  }>;
  narrative: string;
}
