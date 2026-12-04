export type NavSection =
  | 'overview'
  | 'data-analysis'
  | 'delivery-prediction'
  | 'satisfaction-analysis'
  | 'simulator';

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

export interface StructuredRecommendation {
  code: string;
  identified_problem: string;
  supporting_evidence: string;
  suggested_action: string;
  expected_impact: string;
  priority_level: 'CRITICAL' | 'HIGH' | 'MODERATE' | 'LOW';
  requires_human_approval: boolean;
}

export interface PredictionResult {
  inputs: Record<string, string | number>;
  predicted_delivery_min: number;
  conformal_lower_min: number;
  conformal_upper_min: number;
  conformal_interval_width_min: number;
  delay_probability: number;
  dissatisfaction_probability: number;
  predicted_satisfaction: string;
  priority_risk_score: number;
  risk_category: string;
  recommended_action: string;
  shap_explanation: ShapExplanation;
  recommendations: StructuredRecommendation[];
}
