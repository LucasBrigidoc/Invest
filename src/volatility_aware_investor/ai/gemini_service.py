"""
Gemini AI Analysis Service for investment recommendations.

This module provides AI-powered analysis using Google's Gemini model to:
- Analyze individual stocks and provide investment conclusions
- Recommend complementary stocks for portfolio diversification
- Compare multiple stocks and identify the best options for different scenarios
"""

import json
import os
import logging
from typing import Dict, Any, List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

from ..utils.logger import get_logger

logger = get_logger(__name__)


class InvestmentRecommendation(BaseModel):
    """Individual stock investment recommendation."""
    should_invest: bool
    confidence: str
    reasoning: str
    key_strengths: List[str]
    key_risks: List[str]
    investment_horizon: str
    suggested_allocation: str


class ComplementaryStock(BaseModel):
    """Complementary stock recommendation."""
    ticker: str
    name: str
    sector: str
    correlation_benefit: str
    reason: str


class SingleStockAnalysis(BaseModel):
    """Complete AI analysis for a single stock."""
    ticker: str
    recommendation: InvestmentRecommendation
    complementary_stocks: List[ComplementaryStock]
    portfolio_strategy: str
    market_outlook: str
    summary: str


class ComparisonResult(BaseModel):
    """Result of comparing multiple stocks."""
    best_overall: str
    best_for_growth: str
    best_for_income: str
    best_for_stability: str
    detailed_comparison: str
    scenario_analysis: List[Dict[str, str]]
    final_verdict: str


class GeminiAnalysisService:
    """Service for AI-powered stock analysis using Google Gemini."""
    
    def __init__(self):
        """Initialize the Gemini client."""
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set. AI analysis features will be limited.")
            self.client = None
        else:
            self.client = genai.Client(api_key=api_key)
            logger.info("Gemini AI service initialized successfully")
    
    def is_available(self) -> bool:
        """Check if the Gemini service is available."""
        return self.client is not None
    
    def _format_stock_data(self, analysis_data: Dict[str, Any]) -> str:
        """Format stock analysis data for the AI prompt."""
        data_summary = f"""
DADOS DA AÇÃO: {analysis_data.get('ticker', 'N/A')}

PREÇO E SINAL:
- Preço Atual: ${analysis_data.get('current_price', 'N/A'):.2f}
- Sinal de Trading: {analysis_data.get('signal', 'N/A')}
- Tamanho da Posição Sugerida: {analysis_data.get('position_size', 0):.1%}
- Stop Loss: ${analysis_data.get('stop_loss', 'N/A')}
- Take Profit: ${analysis_data.get('take_profit', 'N/A')}

INDICADORES TÉCNICOS:
- Regime de Mercado: {analysis_data.get('regime', 'N/A')}
- Volatilidade (20d): {analysis_data.get('volatility', 0):.2%}
- Momentum: {analysis_data.get('momentum', 0):.2%}
- RSI: {analysis_data.get('rsi', 50):.1f}

MÉTRICAS DE RISCO:
"""
        risk = analysis_data.get('risk_metrics', {})
        data_summary += f"""- VaR 95%: {risk.get('var_95', 'N/A')}
- Sharpe Ratio: {risk.get('sharpe_ratio', 'N/A')}
- Sortino Ratio: {risk.get('sortino_ratio', 'N/A')}
- Alpha: {risk.get('alpha', 'N/A')}
"""
        
        fundamentals = analysis_data.get('fundamentals', {})
        data_summary += f"""
FUNDAMENTOS:
- Market Cap: ${fundamentals.get('market_cap', 0):,.0f}
- P/E Ratio: {fundamentals.get('pe_ratio', 'N/A')}
- P/B Ratio: {fundamentals.get('pb_ratio', 'N/A')}
- Dividend Yield: {fundamentals.get('dividend_yield', 0):.2%} if isinstance(fundamentals.get('dividend_yield'), (int, float)) else 'N/A'
- Setor: {fundamentals.get('sector', 'N/A')}
- Indústria: {fundamentals.get('industry', 'N/A')}
- Beta: {fundamentals.get('beta', 'N/A')}
- Margem de Lucro: {fundamentals.get('profit_margin', 'N/A')}
- ROE: {fundamentals.get('roe', 'N/A')}
"""
        
        macro = analysis_data.get('macro_context', {})
        data_summary += f"""
CONTEXTO MACRO:
- VIX Atual: {macro.get('vix_current', 'N/A')}
- VIX Média 20d: {macro.get('vix_avg_20d', 'N/A')}
- Regime VIX: {macro.get('vix_regime', 'N/A')}
- Regime de Mercado: {macro.get('market_regime', 'N/A')}
"""
        
        rationale = analysis_data.get('signal_rationale', {})
        if rationale:
            data_summary += f"""
JUSTIFICATIVA DO SINAL:
- Score: {rationale.get('score', 'N/A')}
- Suporte 1: ${rationale.get('support_1', 'N/A')}
- Resistência 1: ${rationale.get('resistance_1', 'N/A')}
- Distância da Máxima 52s: {rationale.get('distance_to_52w_high', 0):.2%}
- Distância da Mínima 52s: {rationale.get('distance_to_52w_low', 0):.2%}
- Razões: {', '.join(rationale.get('reasons', []))}
"""
        
        profile = analysis_data.get('company_profile', {})
        if profile:
            data_summary += f"""
PERFIL DA EMPRESA:
- Nome: {profile.get('name', 'N/A')}
- Descrição: {profile.get('description', 'N/A')[:500] if profile.get('description') else 'N/A'}...
- Funcionários: {profile.get('employees', 'N/A')}
"""
        
        recommendations = analysis_data.get('analyst_recommendations', {})
        if recommendations and recommendations.get('summary'):
            summary = recommendations['summary']
            data_summary += f"""
RECOMENDAÇÕES DE ANALISTAS:
- Strong Buy: {summary.get('strongBuy', 0)}
- Buy: {summary.get('buy', 0)}
- Hold: {summary.get('hold', 0)}
- Sell: {summary.get('sell', 0)}
- Strong Sell: {summary.get('strongSell', 0)}
"""
        
        targets = analysis_data.get('price_targets', {})
        if targets:
            data_summary += f"""
PREÇOS ALVO DOS ANALISTAS:
- Atual: ${targets.get('current', 'N/A')}
- Mínimo: ${targets.get('low', 'N/A')}
- Máximo: ${targets.get('high', 'N/A')}
- Médio: ${targets.get('mean', 'N/A')}
"""
        
        return data_summary
    
    async def analyze_single_stock(self, analysis_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Analyze a single stock and provide investment recommendation.
        
        Args:
            analysis_data: Dictionary containing all stock analysis data from Yahoo Finance
            
        Returns:
            Dictionary with AI-generated investment analysis and recommendations
        """
        if not self.is_available():
            return None
        
        try:
            stock_data = self._format_stock_data(analysis_data)
            
            system_prompt = """Você é um analista financeiro experiente e consultor de investimentos. 
Sua tarefa é analisar dados de ações e fornecer recomendações de investimento claras e objetivas em português brasileiro.

Você deve:
1. Analisar todos os dados fornecidos (preço, indicadores técnicos, fundamentos, contexto macro)
2. Dar uma conclusão clara se o investidor deve ou não investir
3. Explicar os principais pontos fortes e riscos
4. Recomendar ações complementares para diversificação do portfólio
5. Sugerir um horizonte de investimento adequado

Seja direto, objetivo e baseie suas conclusões nos dados fornecidos. Responda sempre em português brasileiro."""

            user_prompt = f"""Analise os seguintes dados desta ação e forneça:

1. Uma conclusão clara: INVESTIR ou NÃO INVESTIR
2. Nível de confiança: ALTA, MÉDIA ou BAIXA
3. Justificativa detalhada baseada nos dados
4. Lista de pontos fortes (máximo 5)
5. Lista de riscos principais (máximo 5)
6. Horizonte de investimento recomendado (curto/médio/longo prazo)
7. Sugestão de alocação (conservadora/moderada/agressiva)
8. 3-5 ações complementares para diversificar o portfólio (com ticker, setor e razão)
9. Estratégia geral de portfólio
10. Perspectiva de mercado
11. Resumo executivo em 2-3 frases

{stock_data}

Responda em formato JSON com a seguinte estrutura:
{{
    "should_invest": true/false,
    "confidence": "ALTA/MÉDIA/BAIXA",
    "reasoning": "explicação detalhada",
    "key_strengths": ["força 1", "força 2", ...],
    "key_risks": ["risco 1", "risco 2", ...],
    "investment_horizon": "curto/médio/longo prazo",
    "suggested_allocation": "conservadora/moderada/agressiva",
    "complementary_stocks": [
        {{"ticker": "XXX", "name": "Nome", "sector": "Setor", "correlation_benefit": "benefício", "reason": "razão"}}
    ],
    "portfolio_strategy": "estratégia sugerida",
    "market_outlook": "perspectiva de mercado",
    "summary": "resumo executivo"
}}"""

            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Content(role="user", parts=[types.Part(text=user_prompt)])
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                ),
            )
            
            if response.text:
                result = json.loads(response.text)
                logger.info(f"AI analysis completed for {analysis_data.get('ticker')}")
                return result
            else:
                logger.warning("Empty response from Gemini")
                return None
                
        except Exception as e:
            logger.error(f"Error in AI analysis: {e}")
            return None
    
    async def compare_stocks(
        self, 
        stocks_data: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Compare multiple stocks and identify the best options for different scenarios.
        
        Args:
            stocks_data: List of analysis data dictionaries for each stock
            
        Returns:
            Dictionary with comparison results and recommendations
        """
        if not self.is_available():
            return None
        
        if len(stocks_data) < 2:
            return None
        
        try:
            stocks_summary = ""
            for i, stock in enumerate(stocks_data, 1):
                stocks_summary += f"\n{'='*50}\nAÇÃO {i}: {stock.get('ticker', 'N/A')}\n{'='*50}\n"
                stocks_summary += self._format_stock_data(stock)
            
            system_prompt = """Você é um analista financeiro experiente especializado em comparação de ativos.
Sua tarefa é comparar múltiplas ações e identificar qual é a melhor opção para diferentes perfis e cenários de investimento.

Você deve:
1. Comparar objetivamente todos os indicadores de cada ação
2. Identificar a melhor ação para cada cenário (crescimento, renda, estabilidade)
3. Explicar em qual situação cada ação é preferível
4. Dar um veredito final com justificativa

Seja imparcial, objetivo e baseie suas conclusões exclusivamente nos dados fornecidos. Responda sempre em português brasileiro."""

            user_prompt = f"""Compare as seguintes ações e determine:

1. Qual é a melhor ação GERAL considerando todos os fatores
2. Qual é a melhor para CRESCIMENTO
3. Qual é a melhor para RENDA (dividendos/estabilidade)
4. Qual é a melhor para ESTABILIDADE (menor risco)
5. Análise detalhada de cada ação vs as outras
6. Em quais cenários específicos cada ação seria a melhor escolha
7. Veredito final com recomendação clara

{stocks_summary}

Responda em formato JSON com a seguinte estrutura:
{{
    "best_overall": "TICKER",
    "best_for_growth": "TICKER",
    "best_for_income": "TICKER", 
    "best_for_stability": "TICKER",
    "detailed_comparison": "análise detalhada comparando cada ação",
    "scenario_analysis": [
        {{"scenario": "cenário 1", "best_stock": "TICKER", "reason": "razão"}},
        {{"scenario": "cenário 2", "best_stock": "TICKER", "reason": "razão"}}
    ],
    "final_verdict": "conclusão final com recomendação clara explicando qual ação investir e por quê"
}}"""

            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Content(role="user", parts=[types.Part(text=user_prompt)])
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                ),
            )
            
            if response.text:
                result = json.loads(response.text)
                tickers = [s.get('ticker') for s in stocks_data]
                logger.info(f"AI comparison completed for {tickers}")
                return result
            else:
                logger.warning("Empty response from Gemini for comparison")
                return None
                
        except Exception as e:
            logger.error(f"Error in AI comparison: {e}")
            return None


gemini_service = GeminiAnalysisService()
