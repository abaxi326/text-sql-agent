"""
Multi-Agent Medical Assistant System

A comprehensive medical consultation system that uses multiple specialized AI agents
to provide medication recommendations and clinical trial information based on patient symptoms.

The system employs a multi-agent architecture with the following components:
- Supervisor Agent: Routes cases to appropriate specialists
- Drug Agent: Provides medication recommendations
- Clinical Trial Agent: Searches for experimental treatments
- Coordinator Agent: Synthesizes all responses

Author: Shantam
Version: 1.0
Date: August 2025
"""

import os
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
import requests
import streamlit as st
from fpdf import FPDF
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from typing import List, TypedDict, Literal
from datetime import datetime

# ========== API Configuration ==========
# Configure Together API key for LLM and embedding services
os.environ["TOGETHER_API_KEY"] = "d138942c51f8d626e54f2de153f7ef91a8d8d33abb14d4427bfcdba7e5f5c34e"

# ========== Enhanced State Definition ==========
class AgentState(TypedDict):
    """
    Defines the state structure shared across all agents in the multi-agent system.
    
    This TypedDict ensures type safety and provides a clear contract for the data
    that flows between agents during the medical consultation process.
    
    Attributes:
        symptoms (str): Patient's symptom description
        patient_name (str): Patient's full name
        patient_gender (str): Patient's gender information
        drug_texts (List[str]): List of drug information extracted from PDF documents
        clinical_texts (List[str]): List of clinical trial data from Excel files
        current_agent (str): Currently active agent in the workflow
        supervisor_decision (str): Supervisor's routing decision
        drug_agent_response (str): Drug agent's medication recommendation
        trial_agent_response (str): Clinical trial agent's findings
        final_recommendation (str): Coordinator's final synthesized recommendation
        agent_history (List[str]): Log of agent actions and decisions
        confidence_score (float): Confidence level of the analysis (0.0 to 1.0)
    """
    symptoms: str
    patient_name: str
    patient_gender: str
    drug_texts: List[str]
    clinical_texts: List[str]
    current_agent: str
    supervisor_decision: str
    drug_agent_response: str
    trial_agent_response: str
    final_recommendation: str
    agent_history: List[str]
    confidence_score: float

# ========== Utility Functions ==========

def get_embedding(text: str) -> np.ndarray:
    """
    Generate text embeddings using Together API's embedding model.
    
    This function converts text into numerical vectors that can be used for
    semantic similarity calculations between patient symptoms and medical documents.
    
    Args:
        text (str): Input text to generate embeddings for
        
    Returns:
        np.ndarray: Embedding vector as a numpy array
        
    Raises:
        RuntimeError: If API request fails or returns unexpected format
        
    Example:
        >>> embedding = get_embedding("patient has fever and headache")
        >>> print(embedding.shape)  # (768,) for the bert model
    """
    url = "https://api.together.xyz/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {os.environ['TOGETHER_API_KEY']}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "togethercomputer/m2-bert-80M-32k-retrieval",
        "input": text
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code != 200:
            raise RuntimeError(f"Together API Error: {response.status_code} - {response.text}")

        result = response.json()
        if "data" in result and len(result["data"]) > 0:
            return np.array(result["data"][0]["embedding"])
        else:
            raise RuntimeError("Unexpected embedding format received from Together API.")
    except Exception as e:
        raise RuntimeError(f"Failed to generate embedding: {str(e)}")

def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Cosine similarity measures the cosine of the angle between two vectors,
    providing a metric of similarity that is independent of vector magnitude.
    Values range from -1 (opposite) to 1 (identical).
    
    Args:
        v1 (np.ndarray): First vector
        v2 (np.ndarray): Second vector
        
    Returns:
        float: Cosine similarity score between -1 and 1
        
    Example:
        >>> v1 = np.array([1, 2, 3])
        >>> v2 = np.array([4, 5, 6])
        >>> similarity = cosine_sim(v1, v2)
        >>> print(f"Similarity: {similarity:.3f}")
    """
    # Add small epsilon to prevent division by zero
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def get_llm_response(prompt: str, max_tokens: int = 512) -> str:
    """
    Generate text response using Together's LLM API.
    
    This function sends a prompt to the Mistral-7B model and returns the generated
    response. It's used by all agents to generate their specialized recommendations.
    
    Args:
        prompt (str): Input prompt for the language model
        max_tokens (int, optional): Maximum number of tokens to generate. Defaults to 512.
        
    Returns:
        str: Generated response from the model, or None if request fails
        
    Example:
        >>> prompt = "What medication is recommended for headaches?"
        >>> response = get_llm_response(prompt, max_tokens=256)
        >>> print(response)
    """
    url = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {os.environ['TOGETHER_API_KEY']}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "mistralai/Mistral-7B-Instruct-v0.1",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,  # Lower temperature for more consistent medical advice
        "max_tokens": max_tokens
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code != 200:
            return None
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"LLM API Error: {str(e)}")
        return None

# ========== Data Loading Functions ==========

def load_drug_texts(pdf_dir: str) -> List[str]:
    """
    Load and extract text content from PDF files containing drug information.
    
    This function processes all PDF files in the specified directory, extracting
    text content that will be used by the Drug Agent for medication recommendations.
    
    Args:
        pdf_dir (str): Directory path containing PDF files with drug information
        
    Returns:
        List[str]: List of extracted text strings, one per PDF file
        
    Raises:
        FileNotFoundError: If the specified directory doesn't exist
        Exception: If PDF processing fails
        
    Example:
        >>> drug_texts = load_drug_texts("./drug_pdfs/")
        >>> print(f"Loaded {len(drug_texts)} drug documents")
    """
    texts = []
    
    try:
        # Check if directory exists
        if not os.path.exists(pdf_dir):
            raise FileNotFoundError(f"Directory not found: {pdf_dir}")
            
        # Process each PDF file in the directory
        for file in os.listdir(pdf_dir):
            if file.endswith(".pdf"):
                file_path = os.path.join(pdf_dir, file)
                try:
                    # Open PDF and extract text from all pages
                    doc = fitz.open(file_path)
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    
                    # Only add non-empty text content
                    if text.strip():
                        texts.append(text.strip())
                    doc.close()
                    
                except Exception as e:
                    print(f"Error processing {file}: {str(e)}")
                    continue
                    
    except Exception as e:
        print(f"Error loading drug texts: {str(e)}")
        
    return texts

def load_clinical_trials(filepath: str) -> List[str]:
    """
    Load clinical trial data from Excel file and format for agent processing.
    
    This function reads clinical trial information from an Excel file and formats
    it into structured text that can be processed by the Clinical Trial Agent.
    
    Args:
        filepath (str): Path to Excel file containing clinical trial data
        
    Returns:
        List[str]: List of formatted clinical trial descriptions
        
    Expected Excel columns:
        - Condition: Medical condition being studied
        - Intervention: Treatment or intervention being tested
        - Summary: Brief summary of the trial
        
    Example:
        >>> trials = load_clinical_trials("./clinical_trials.xlsx")
        >>> print(f"Loaded {len(trials)} clinical trials")
    """
    texts = []
    
    try:
        # Check if file exists first
        if not os.path.exists(filepath):
            print(f"Clinical trials file not found: {filepath}")
            return texts
            
        # Load Excel file into DataFrame
        df = pd.read_excel(filepath)
        print(f"Excel file loaded successfully. Shape: {df.shape}")
        
        # Debug: Print column names to see what's available
        print(f"Available columns: {list(df.columns)}")
        
        # Process each row to create formatted trial descriptions
        for _, row in df.iterrows():
            parts = []
            
            # Extract and format available information (case-insensitive column matching)
            for col in df.columns:
                col_lower = col.lower()
                if 'condition' in col_lower and pd.notna(row[col]):
                    parts.append(f"Condition: {row[col]}")
                elif 'intervention' in col_lower and pd.notna(row[col]):
                    parts.append(f"Intervention: {row[col]}")
                elif 'summary' in col_lower and pd.notna(row[col]):
                    parts.append(f"Summary: {row[col]}")
                elif 'title' in col_lower and pd.notna(row[col]):
                    parts.append(f"Title: {row[col]}")
                elif 'description' in col_lower and pd.notna(row[col]):
                    parts.append(f"Description: {row[col]}")
            
            # Join parts and add to collection if not empty
            joined = " ".join(str(p) for p in parts).strip()
            if joined:
                texts.append(joined)
        
        print(f"Successfully processed {len(texts)} clinical trial records")
                
    except Exception as e:
        print(f"Error loading clinical trials: {str(e)}")
        
    return texts

# ========== Agent Implementations ==========

def supervisor_agent(state: AgentState) -> AgentState:
    """
    Supervisor Agent: Analyzes symptoms and routes to appropriate specialist agent.
    
    The supervisor acts as the entry point for the multi-agent system, analyzing
    patient symptoms to determine which specialist agent should handle the case first.
    This routing decision is based on symptom complexity, severity, and treatment options.
    
    Decision Logic:
    - Routes to Drug Agent for standard symptoms with known treatments
    - Routes to Trial Agent for complex/rare conditions requiring experimental treatments
    
    Args:
        state (AgentState): Current system state containing patient information
        
    Returns:
        AgentState: Updated state with supervisor decision and routing information
        
    State Updates:
        - supervisor_decision: Either "DRUG_AGENT" or "TRIAL_AGENT"
        - current_agent: Set to "supervisor"
        - agent_history: Logs the routing decision
    """
    symptoms = state["symptoms"]
    
    # Create prompt for supervisor decision making
    supervisor_prompt = f"""
    You are a Medical Supervisor Agent. Analyze the following patient symptoms and decide which specialist should handle this case first.

    Patient Symptoms: {symptoms}

    Based on the symptoms, should we:
    1. Start with DRUG_AGENT (for standard medication recommendations)
    2. Start with TRIAL_AGENT (for experimental treatments or clinical trials)

    Consider:
    - Severity and complexity of symptoms
    - Standard treatment availability
    - Need for experimental treatments

    Respond with either "DRUG_AGENT" or "TRIAL_AGENT" and provide a brief reasoning.
    Format: DECISION: [AGENT_NAME] | REASONING: [your reasoning]
    """
    
    try:
        # Get LLM response for routing decision
        response = get_llm_response(supervisor_prompt, max_tokens=256)
        
        # Parse response to determine routing
        if response and "DRUG_AGENT" in response:
            decision = "DRUG_AGENT"
        elif response and "TRIAL_AGENT" in response:
            decision = "TRIAL_AGENT"
        else:
            decision = "DRUG_AGENT"  # Conservative default for safety
        
        # Update state with decision
        state["supervisor_decision"] = decision
        state["current_agent"] = "supervisor"
        state["agent_history"].append(f"Supervisor: Routing to {decision}")
        
    except Exception as e:
        # Fallback to safe default if LLM fails
        state["supervisor_decision"] = "DRUG_AGENT"
        state["current_agent"] = "supervisor"
        state["agent_history"].append(f"Supervisor: Error occurred, defaulting to DRUG_AGENT")
    
    return state

def drug_agent(state: AgentState) -> AgentState:
    """
    Drug Agent: Specialized in medication recommendations based on symptom analysis.
    
    This agent uses semantic similarity between patient symptoms and drug documentation
    to provide targeted medication recommendations. It employs embedding-based matching
    to find the most relevant drug information and generates specific treatment advice.
    
    Confidence Thresholds:
    - >0.6: High confidence, provides specific recommendation
    - 0.4-0.6: Medium confidence, provides cautious recommendation
    - <0.4: Low confidence, refers to trial agent
    
    Args:
        state (AgentState): Current system state with patient symptoms and drug texts
        
    Returns:
        AgentState: Updated state with drug recommendation and confidence score
        
    State Updates:
        - drug_agent_response: Medication recommendation or referral notice
        - confidence_score: Similarity score between symptoms and matched document
        - current_agent: Set to "drug_agent"
        - agent_history: Logs analysis results
    """
    symptoms = state["symptoms"]
    drug_texts = state["drug_texts"]
    
    # Update current agent tracking
    state["current_agent"] = "drug_agent"
    state["agent_history"].append("Drug Agent: Analyzing symptoms for medication recommendations")
    
    try:
        # Generate embedding for patient symptoms
        symp_emb = get_embedding(symptoms)
        similarities = []
        
        # Calculate similarity with each drug document
        for doc in drug_texts:
            # Limit text length for embedding to avoid token limits
            doc_emb = get_embedding(doc[:1000])
            sim = cosine_sim(symp_emb, doc_emb)
            similarities.append(sim)
        
        # Find best matching document
        best_idx = int(np.argmax(similarities))
        best_similarity = similarities[best_idx]
        
        # Make recommendation based on confidence level
        if best_similarity > 0.6:  # High confidence threshold
            drug_prompt = f"""
            You are a Drug Specialist Agent. Based on the following medical document and patient symptoms, provide a specific medication recommendation.

            Patient Symptoms: {symptoms}
            
            Relevant Medical Document:
            {drug_texts[best_idx][:2000]}
            
            Provide:
            1. Specific medication recommendation
            2. Dosage if available
            3. Confidence level (High/Medium/Low)
            4. Any important warnings or considerations

            If you cannot provide a safe recommendation, respond with "REFER_TO_TRIAL_AGENT".
            """
            
            response = get_llm_response(drug_prompt, max_tokens=512)
            
            if response and "REFER_TO_TRIAL_AGENT" not in response:
                state["drug_agent_response"] = response
                state["confidence_score"] = best_similarity
                state["agent_history"].append(f"Drug Agent: Found suitable medication (confidence: {best_similarity:.2f})")
            else:
                state["drug_agent_response"] = "REFER_TO_TRIAL_AGENT"
                state["agent_history"].append("Drug Agent: No suitable medication found, referring to Trial Agent")
        
        elif best_similarity > 0.4:  # Medium confidence
            state["drug_agent_response"] = "LOW_CONFIDENCE_RECOMMENDATION"
            state["confidence_score"] = best_similarity
            state["agent_history"].append(f"Drug Agent: Low confidence recommendation (confidence: {best_similarity:.2f})")
        
        else:  # Low confidence - refer to trial agent
            state["drug_agent_response"] = "REFER_TO_TRIAL_AGENT"
            state["confidence_score"] = best_similarity
            state["agent_history"].append("Drug Agent: No suitable medication found, referring to Trial Agent")
            
    except Exception as e:
        # Handle errors gracefully by referring to trial agent
        state["drug_agent_response"] = "REFER_TO_TRIAL_AGENT"
        state["agent_history"].append(f"Drug Agent: Error occurred - {str(e)}")
    
    return state

def clinical_trial_agent(state: AgentState) -> AgentState:
    """
    Clinical Trial Agent: Specialized in experimental treatments and clinical trials.
    
    This agent searches through clinical trial databases to find experimental treatments
    and ongoing studies that might be relevant to the patient's condition. It uses
    semantic matching to identify relevant trials and provides information about
    eligibility, risks, and potential benefits.
    
    Args:
        state (AgentState): Current system state with symptoms and clinical trial data
        
    Returns:
        AgentState: Updated state with clinical trial recommendations
        
    State Updates:
        - trial_agent_response: Clinical trial findings and recommendations
        - current_agent: Set to "trial_agent"
        - agent_history: Logs search results
        
    Note:
        Uses lower confidence threshold (0.3) than drug agent since experimental
        treatments may be considered even with lower similarity scores.
    """
    symptoms = state["symptoms"]
    clinical_texts = state["clinical_texts"]
    
    # Update current agent tracking
    state["current_agent"] = "trial_agent"
    state["agent_history"].append("Clinical Trial Agent: Searching for relevant clinical trials")
    
    try:
        # Generate embedding for patient symptoms
        symp_emb = get_embedding(symptoms)
        similarities = []
        
        # Calculate similarity with each clinical trial
        for text in clinical_texts:
            text_emb = get_embedding(text[:1000])  # Limit text length
            sim = cosine_sim(symp_emb, text_emb)
            similarities.append(sim)
        
        # Find best matching trial
        best_idx = int(np.argmax(similarities))
        best_similarity = similarities[best_idx]
        
        # Lower threshold for trials since experimental treatments may be worth considering
        if best_similarity > 0.3:
            trial_prompt = f"""
            You are a Clinical Trial Specialist Agent. Based on the following clinical trial information and patient symptoms, provide recommendations.

            Patient Symptoms: {symptoms}
            
            Relevant Clinical Trial Information:
            {clinical_texts[best_idx]}
            
            Provide:
            1. Description of relevant clinical trial or experimental treatment
            2. Eligibility criteria if available
            3. Potential benefits and risks
            4. Next steps for patient
            
            Be honest about limitations and experimental nature of treatments.
            """
            
            response = get_llm_response(trial_prompt, max_tokens=512)
            state["trial_agent_response"] = response if response else "No suitable clinical trials found."
            state["agent_history"].append(f"Trial Agent: Found relevant clinical trial (confidence: {best_similarity:.2f})")
        
        else:
            state["trial_agent_response"] = "No suitable clinical trials found for the given symptoms."
            state["agent_history"].append("Trial Agent: No relevant clinical trials found")
            
    except Exception as e:
        # Handle errors gracefully
        state["trial_agent_response"] = "Error occurred while searching for clinical trials."
        state["agent_history"].append(f"Trial Agent: Error occurred - {str(e)}")
    
    return state

def coordinator_agent(state: AgentState) -> AgentState:
    """
    Coordinator Agent: Combines results from all agents and provides final recommendation.
    
    This agent serves as the final decision maker, synthesizing information from all
    specialist agents to provide a comprehensive, evidence-based medical recommendation.
    It prioritizes safety, considers all available options, and provides clear guidance.
    
    Key Responsibilities:
    - Synthesize drug and trial agent responses
    - Prioritize evidence-based treatments
    - Provide comprehensive recommendations
    - Include appropriate medical disclaimers
    - Generate professional consultation summary
    
    Args:
        state (AgentState): Complete system state with all agent responses
        
    Returns:
        AgentState: Final state with comprehensive medical recommendation
        
    State Updates:
        - final_recommendation: Synthesized recommendation from all agents
        - current_agent: Set to "coordinator"
        - agent_history: Logs coordination completion
    """
    state["current_agent"] = "coordinator"
    state["agent_history"].append("Coordinator Agent: Combining agent responses")
    
    # Gather responses from specialist agents
    drug_response = state.get("drug_agent_response", "")
    trial_response = state.get("trial_agent_response", "")
    
    # Create comprehensive coordination prompt
    coordinator_prompt = f"""
    You are a Medical Coordinator Agent. Combine the responses from specialist agents into a comprehensive recommendation.

    Patient Symptoms: {state["symptoms"]}
    
    Drug Agent Response: {drug_response}
    Clinical Trial Agent Response: {trial_response}
    
    Agent History: {'; '.join(state["agent_history"])}
    
    Provide a final, comprehensive medical recommendation that:
    1. Synthesizes all available information
    2. Prioritizes safety and evidence-based treatments
    3. Includes both standard and experimental options if applicable
    4. Provides clear next steps for the patient
    5. Includes appropriate disclaimers about consulting healthcare professionals
    
    Format as a professional medical consultation summary.
    """
    
    try:
        # Generate final coordinated recommendation
        final_response = get_llm_response(coordinator_prompt, max_tokens=800)
        state["final_recommendation"] = final_response if final_response else "Please consult with a healthcare professional for proper medical advice."
        state["agent_history"].append("Coordinator Agent: Final recommendation prepared")
        
    except Exception as e:
        # Provide safe fallback recommendation
        state["final_recommendation"] = "Please consult with a healthcare professional for proper medical advice."
        state["agent_history"].append(f"Coordinator Agent: Error occurred - {str(e)}")
    
    return state

# ========== Graph Flow Control Functions ==========

def route_after_supervisor(state: AgentState) -> Literal["drug_agent", "trial_agent"]:
    """
    Determine routing after supervisor analysis.
    
    Args:
        state (AgentState): Current state with supervisor decision
        
    Returns:
        Literal["drug_agent", "trial_agent"]: Next agent to execute
    """
    decision = state.get("supervisor_decision", "DRUG_AGENT")
    return "drug_agent" if decision == "DRUG_AGENT" else "trial_agent"

def route_after_drug_agent(state: AgentState) -> Literal["trial_agent", "coordinator"]:
    """
    Determine routing after drug agent analysis.
    
    Args:
        state (AgentState): Current state with drug agent response
        
    Returns:
        Literal["trial_agent", "coordinator"]: Next agent to execute
    """
    response = state.get("drug_agent_response", "")
    # Route to trial agent if drug agent couldn't provide recommendation
    if "REFER_TO_TRIAL_AGENT" in response:
        return "trial_agent"
    return "coordinator"

def route_after_trial_agent(state: AgentState) -> Literal["coordinator"]:
    """
    Route to coordinator after trial agent (always goes to coordinator).
    
    Args:
        state (AgentState): Current state
        
    Returns:
        Literal["coordinator"]: Always routes to coordinator
    """
    return "coordinator"

# ========== Text Processing Functions ==========

def clean_text_for_pdf(text: str) -> str:
    """
    Clean text to remove problematic Unicode characters for PDF generation.
    
    PDF generation can fail with certain Unicode characters. This function
    replaces common problematic characters with ASCII equivalents to ensure
    reliable PDF creation.
    
    Args:
        text (str): Input text that may contain Unicode characters
        
    Returns:
        str: Cleaned text with ASCII-safe characters
        
    Character Replacements:
        - Unicode bullets → ASCII asterisk
        - Smart quotes → Regular quotes
        - Em/en dashes → Hyphens
        - Special symbols → Text equivalents
        - Non-ASCII chars → Question marks
    """
    if not text:
        return ""
    
    # Define Unicode to ASCII replacements
    replacements = {
        '\u2022': '* ',      # Bullet point
        '\u2013': '-',       # En dash
        '\u2014': '--',      # Em dash
        '\u2018': "'",       # Left single quotation mark
        '\u2019': "'",       # Right single quotation mark
        '\u201c': '"',       # Left double quotation mark
        '\u201d': '"',       # Right double quotation mark
        '\u2026': '...',     # Horizontal ellipsis
        '\u00a0': ' ',       # Non-breaking space
        '\u00b0': ' degrees', # Degree symbol
        '\u00ae': '(R)',     # Registered trademark
        '\u00a9': '(C)',     # Copyright
        '\u2122': '(TM)',    # Trademark
    }
    
    # Apply replacements
    cleaned_text = text
    for unicode_char, replacement in replacements.items():
        cleaned_text = cleaned_text.replace(unicode_char, replacement)
    
    # Remove any remaining non-ASCII characters
    cleaned_text = ''.join(char if ord(char) < 128 else '?' for char in cleaned_text)
    
    return cleaned_text

# ========== PDF Generation Functions ==========

def create_prescription_pdf(state: AgentState) -> str:
    """
    Create comprehensive prescription PDF report from multi-agent analysis.
    
    Generates a professional medical consultation report containing all agent
    responses, patient information, analysis metrics, and recommendations.
    Falls back to text file if PDF generation fails.
    
    Args:
        state (AgentState): Complete analysis state from all agents
        
    Returns:
        str: Path to generated file (PDF or TXT fallback)
        
    PDF Sections:
        1. Header with system information
        2. Patient demographics
        3. Symptom description
        4. Agent analysis process
        5. Individual agent responses
        6. Final coordinated recommendation
        7. Confidence metrics
        8. Medical disclaimers
        
    Raises:
        Exception: If both PDF and text file generation fail
    """
    try:
        # Initialize PDF document
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        
        # Document Header
        pdf.set_font("Arial", "B", 16)
        pdf.cell(200, 10, txt="Multi-Agent Medical Consultation Report", ln=1, align='C')
        pdf.ln(10)
        
        # Patient Information Section
        pdf.set_font("Arial", "B", 12)
        pdf.cell(200, 10, txt="Patient Information:", ln=1)
        pdf.set_font("Arial", size=10)
        pdf.cell(200, 8, txt=f"Name: {clean_text_for_pdf(state['patient_name'])}", ln=1)
        pdf.cell(200, 8, txt=f"Gender: {clean_text_for_pdf(state['patient_gender'])}", ln=1)
        pdf.cell(200, 8, txt=f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=1)
        pdf.ln(5)
        
        # Symptoms Section
        pdf.set_font("Arial", "B", 12)
        pdf.cell(200, 10, txt="Symptoms:", ln=1)
        pdf.set_font("Arial", size=10)
        cleaned_symptoms = clean_text_for_pdf(state['symptoms'])
        pdf.multi_cell(0, 8, txt=cleaned_symptoms)
        pdf.ln(5)
        
        # Agent Process Section
        pdf.set_font("Arial", "B", 12)
        pdf.cell(200, 10, txt="Agent Analysis Process:", ln=1)
        pdf.set_font("Arial", size=9)
        for i, step in enumerate(state['agent_history'], 1):
            cleaned_step = clean_text_for_pdf(step)
            pdf.multi_cell(0, 6, txt=f"{i}. {cleaned_step}")
        pdf.ln(5)
        
        # Drug Agent Response Section (if available)
        if state.get('drug_agent_response') and "REFER_TO_TRIAL_AGENT" not in state['drug_agent_response']:
            pdf.set_font("Arial", "B", 12)
            pdf.cell(200, 10, txt="Drug Agent Recommendation:", ln=1)
            pdf.set_font("Arial", size=10)
            cleaned_drug_response = clean_text_for_pdf(state['drug_agent_response'])
            pdf.multi_cell(0, 8, txt=cleaned_drug_response)
            pdf.ln(5)
        
        # Trial Agent Response Section (if available)
        if state.get('trial_agent_response'):
            pdf.set_font("Arial", "B", 12)
            pdf.cell(200, 10, txt="Clinical Trial Agent Findings:", ln=1)
            pdf.set_font("Arial", size=10)
            cleaned_trial_response = clean_text_for_pdf(state['trial_agent_response'])
            pdf.multi_cell(0, 8, txt=cleaned_trial_response)
            pdf.ln(5)
        
        # Final Recommendation Section
        pdf.set_font("Arial", "B", 12)
        pdf.cell(200, 10, txt="Final Coordinated Recommendation:", ln=1)
        pdf.set_font("Arial", size=10)
        cleaned_recommendation = clean_text_for_pdf(state['final_recommendation'])
        pdf.multi_cell(0, 8, txt=cleaned_recommendation)
        
        # Confidence Metrics Section (if available)
        if state.get('confidence_score', 0) > 0:
            pdf.ln(5)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(200, 10, txt="Analysis Metrics:", ln=1)
            pdf.set_font("Arial", size=10)
            pdf.cell(200, 8, txt=f"Confidence Score: {state['confidence_score']:.2f}", ln=1)
        
        # Medical Disclaimer Section
        pdf.ln(10)
        pdf.set_font("Arial", "I", 8)
        disclaimer_text = ("DISCLAIMER: This is an AI-generated consultation report. "
                          "Please consult with qualified healthcare professionals before making any medical decisions.")
        pdf.multi_cell(0, 6, txt=disclaimer_text)
        
        # Save PDF
        pdf.output("multi_agent_prescription.pdf")
        return "multi_agent_prescription.pdf"
        
    except Exception as pdf_error:
        # Fallback to text file if PDF generation fails
        try:
            with open("multi_agent_report.txt", "w", encoding="utf-8") as f:
                f.write("MULTI-AGENT MEDICAL CONSULTATION REPORT\n")
                f.write("="*50 + "\n\n")
                f.write(f"Patient: {state['patient_name']}\n")
                f.write(f"Gender: {state['patient_gender']}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
                f.write(f"Symptoms:\n{state['symptoms']}\n\n")
                f.write("Agent Analysis Process:\n")
                for i, step in enumerate(state['agent_history'], 1):
                    f.write(f"{i}. {step}\n")
                f.write(f"\nFinal Recommendation:\n{state['final_recommendation']}\n")
                f.write(f"\nConfidence Score: {state.get('confidence_score', 0):.2f}\n")
                f.write("\nDISCLAIMER: This is an AI-generated consultation report. "
                       "Please consult with qualified healthcare professionals before making any medical decisions.\n")
            return "multi_agent_report.txt"
        except Exception as txt_error:
            raise Exception(f"Failed to generate both PDF and text report: PDF Error - {pdf_error}, Text Error - {txt_error}")

# ========== Multi-Agent Graph Construction ==========

def build_multi_agent_graph(drug_texts: List[str], clinical_texts: List[str]) -> StateGraph:
    """
    Build the multi-agent workflow graph using LangGraph.
    
    Constructs a directed graph that defines the flow of execution between
    different medical specialist agents. The graph ensures proper routing
    based on agent decisions and maintains state consistency throughout
    the consultation process.
    
    Graph Flow:
    1. supervisor → (drug_agent | trial_agent)  # Initial routing
    2. drug_agent → (trial_agent | coordinator)  # Based on drug findings
    3. trial_agent → coordinator                 # Always to final synthesis
    4. coordinator → END                         # Terminal state
    
    Args:
        drug_texts (List[str]): Processed drug information for Drug Agent
        clinical_texts (List[str]): Processed trial data for Trial Agent
        
    Returns:
        StateGraph: Compiled LangGraph workflow ready for execution
        
    Example:
        >>> drug_data = load_drug_texts("./drug_pdfs/")
        >>> trial_data = load_clinical_trials("./trials.xlsx")
        >>> graph = build_multi_agent_graph(drug_data, trial_data)
        >>> result = graph.invoke(initial_state)
    """
    # Initialize the state graph
    workflow = StateGraph(AgentState)
    
    # Add all agent nodes to the graph
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("drug_agent", drug_agent)
    workflow.add_node("trial_agent", clinical_trial_agent)
    workflow.add_node("coordinator", coordinator_agent)
    
    # Set the entry point (first agent to execute)
    workflow.set_entry_point("supervisor")
    
    # Add conditional edges based on agent decisions
    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "drug_agent": "drug_agent",
            "trial_agent": "trial_agent"
        }
    )
    
    workflow.add_conditional_edges(
        "drug_agent",
        route_after_drug_agent,
        {
            "trial_agent": "trial_agent",
            "coordinator": "coordinator"
        }
    )
    
    workflow.add_conditional_edges(
        "trial_agent",
        route_after_trial_agent,
        {
            "coordinator": "coordinator"
        }
    )
    
    # Set terminal state
    workflow.add_edge("coordinator", END)
    
    # Compile and return the executable graph
    return workflow.compile()

# ========== Streamlit User Interface ==========

# Configure Streamlit page settings
st.set_page_config(
    page_title="Multi-Agent Medical Assistant", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional medical interface styling
st.markdown("""
    <style>
    /* Main header styling with medical gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Title styling with professional typography */
    .main-title {
        font-size: 2.5rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Subtitle with refined appearance */
    .main-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-bottom: 0;
        font-weight: 300;
    }
    
    /* Section headers with medical theme */
    .section-header {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    /* Drug agent response cards */
    .agent-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #28a745;
        transition: transform 0.2s ease;
    }
    
    .agent-card:hover {
        transform: translateY(-2px);
    }
    
    /* Clinical trial response cards */
    .trial-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #17a2b8;
        transition: transform 0.2s ease;
    }
    
    .trial-card:hover {
        transform: translateY(-2px);
    }
    
    /* Final recommendation with prominence */
    .final-recommendation {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Metrics display cards */
    .metrics-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    /* Download section styling */
    .download-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-top: 1.5rem;
        border: 2px dashed #667eea;
    }
    
    /* Button enhancements */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    </style>
""", unsafe_allow_html=True)

# Main application header
st.markdown("""
    <div class="main-header">
        <div class="main-title">🏥 Multi-Agent Medical Assistant</div>
        <div class="main-subtitle">Advanced AI system with specialized agents for comprehensive medical consultation</div>
    </div>
""", unsafe_allow_html=True)

# Create main layout columns
col1, col2 = st.columns([1, 2])

# Left column: Patient information input
with col1:
    st.markdown('<div class="section-header"><h3>👤 Patient Information</h3></div>', unsafe_allow_html=True)
    
    # Patient demographic inputs
    patient_name = st.text_input(
        "Patient Name", 
        value="Alice Smith", 
        placeholder="Enter patient name",
        help="Full name of the patient for medical records"
    )
    
    patient_gender = st.selectbox(
        "Gender", 
        ["Not specified", "Female", "Male", "Other"],
        help="Patient's gender information for treatment considerations"
    )
    
    st.markdown('<div class="section-header"><h3>🩺 Common Symptoms</h3></div>', unsafe_allow_html=True)
    
    # Predefined common symptoms for quick selection
    common_symptoms = [
        "Lump in the breast",
        "Breast pain",
        "Change in breast shape",
        "Nipple discharge",
        "Skin dimpling or puckering",
        "Swollen lymph nodes",
        "Breast swelling",
        "Skin redness or scaling"
    ]
    
    selected_symptom = st.selectbox(
        "Select a common symptom", 
        ["None"] + common_symptoms,
        help="Choose from common symptoms or select 'None' to enter custom symptoms"
    )

# Right column: Detailed symptom description
with col2:
    st.markdown('<div class="section-header"><h3>📝 Detailed Symptom Description</h3></div>', unsafe_allow_html=True)
    
    # Detailed symptom input area
    symptoms_input = st.text_area(
        "Describe the patient's symptoms in detail", 
        value="" if selected_symptom == "None" else selected_symptom, 
        height=200,
        placeholder="Please provide a detailed description of the symptoms, including onset, duration, severity, and any associated factors...",
        help="The more detailed the description, the better the AI agents can provide targeted recommendations"
    )

# Initialize session state for agent status tracking
if 'agent_status' not in st.session_state:
    st.session_state.agent_status = []

# Define file paths for medical data
drug_pdf_dir = r"C:\\Users\\A8670\\Python Training\\Project1\\.vscode\\drug_pdfs"
clinical_excel_path = r"C:\\Users\\A8670\\Python Training\\Project1\\.vscode\\clinical_trials.xlsx"

# Initialize multi-agent system (cached in session state)
if 'multi_agent_graph' not in st.session_state:
    with st.spinner("🔄 Initializing Multi-Agent Medical System..."):
        try:
            # Load medical knowledge base
            drug_texts = load_drug_texts(drug_pdf_dir)
            clinical_texts = load_clinical_trials(clinical_excel_path)
            
            # Store in session state for reuse
            st.session_state.drug_texts = drug_texts
            st.session_state.clinical_texts = clinical_texts
            
            # Build the multi-agent graph
            st.session_state.multi_agent_graph = build_multi_agent_graph(drug_texts, clinical_texts)
            
            # Display success message with metrics
            st.success(f"✅ Multi-Agent System Ready - Loaded {len(drug_texts)} drug documents and {len(clinical_texts)} clinical trials")
            
        except Exception as e:
            # Handle initialization errors gracefully
            st.error(f"❌ Error initializing system: {str(e)}")
            st.session_state.drug_texts = []
            st.session_state.clinical_texts = []
            st.session_state.multi_agent_graph = None

# Main analysis button
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_button = st.button(
        "🚀 Start Medical Analysis", 
        type="primary", 
        use_container_width=True,
        help="Begin multi-agent analysis of the patient's symptoms"
    )

# Main analysis execution
if analyze_button:
    # Input validation
    if not symptoms_input.strip():
        st.error("⚠️ Please enter symptoms before starting analysis.")
    elif st.session_state.multi_agent_graph is None:
        st.error("❌ Multi-agent system not initialized. Please refresh the page.")
    else:
        # Create progress tracking interface
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Initialize the agent state with patient information
            initial_state = {
                "symptoms": symptoms_input,
                "patient_name": patient_name,
                "patient_gender": patient_gender,
                "drug_texts": st.session_state.drug_texts,
                "clinical_texts": st.session_state.clinical_texts,
                "current_agent": "",
                "supervisor_decision": "",
                "drug_agent_response": "",
                "trial_agent_response": "",
                "final_recommendation": "",
                "agent_history": [],
                "confidence_score": 0.0
            }
            
            # Execute multi-agent analysis
            status_text.text("🔄 Multi-Agent Analysis in Progress...")
            
            # Run the graph and get results
            result = st.session_state.multi_agent_graph.invoke(initial_state)
            
            # Update progress indicators
            progress_bar.progress(100)
            status_text.text("✅ Analysis Complete")
            
            # Display results in organized columns
            col1, col2 = st.columns(2)
            
            # Drug Agent Results (Left Column)
            with col1:
                if result["drug_agent_response"] and "REFER_TO_TRIAL_AGENT" not in result["drug_agent_response"]:
                    st.markdown("""
                        <div class="agent-card">
                            <h4>💊 Drug Recommendation</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    st.info(result["drug_agent_response"])
            
            # Clinical Trial Results (Right Column)
            with col2:
                if result["trial_agent_response"]:
                    st.markdown("""
                        <div class="trial-card">
                            <h4>🧪 Clinical Trial Findings</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    st.info(result["trial_agent_response"])
            
            # Final Coordinated Recommendation (Full Width)
            st.markdown("""
                <div class="final-recommendation">
                    <h3>🎯 Final Medical Recommendation</h3>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"**{result['final_recommendation']}**")
            
            # Metrics and Download Section
            col1, col2 = st.columns(2)
            
            # Confidence Metrics (Left)
            with col1:
                if result["confidence_score"] > 0:
                    st.markdown("""
                        <div class="metrics-card">
                            <h4>📊 Analysis Confidence</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    st.metric("Confidence Score", f"{result['confidence_score']:.2f}")
            
            # Report Download (Right)
            with col2:
                try:
                    # Generate comprehensive medical report
                    pdf_path = create_prescription_pdf(result)
                    
                    # Determine file format and setup download
                    if pdf_path.endswith('.pdf'):
                        mime_type = "application/pdf"
                        file_name = "medical_consultation_report.pdf"
                        label = "📄 Download Medical Report (PDF)"
                    else:
                        mime_type = "text/plain"
                        file_name = "medical_consultation_report.txt"
                        label = "📄 Download Medical Report (TXT)"
                    
                    st.markdown("""
                        <div class="download-section">
                            <h4>📥 Download Report</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Provide download functionality
                    with open(pdf_path, "rb") as file:
                        st.download_button(
                            label=label,
                            data=file.read(),
                            file_name=file_name,
                            mime=mime_type,
                            use_container_width=True,
                            help="Download comprehensive medical consultation report"
                        )
                        
                except Exception as pdf_error:
                    st.warning(f"⚠️ Report generation encountered an issue: {str(pdf_error)}")
                    st.info("📋 Report data is still available above. You can copy the text manually.")
                
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            st.info("Please try again or contact support if the problem persists.")

# ========== Sidebar Information Panel ==========

st.sidebar.markdown("---")
st.sidebar.markdown("⚠️ **Important Medical Notice**")
st.sidebar.caption("This is an AI assistant designed for educational and research purposes only. "
                  "Always consult qualified healthcare professionals for medical decisions. "
                  "This system should not replace professional medical diagnosis or treatment.")

st.sidebar.markdown("---")
st.sidebar.markdown("🔧 **Technical Support**")
st.sidebar.caption("For technical issues or questions about the system, "
                  "please contact the development team. All medical consultations "
                  "should be directed to licensed healthcare providers.")

# ========== Footer ==========
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; font-size: 0.8em;'>"
    "Multi-Agent Medical Assistant v1.0 | Powered by Advanced AI | "
    "© 2024 Medical AI Research Team"
    "</div>", 
    unsafe_allow_html=True
)