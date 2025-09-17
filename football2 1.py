import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from gurobipy import Model, GRB

pd.set_option('display.max_columns', None)

class PlayerAnalyzer:
    """Classe per l'analisi e valutazione dei giocatori"""
    
    CRITERI_MINIMIZZAZIONE = {
        'Età': 'Età giovane è meglio',
        'Reti subite': 'Meno reti subite è meglio',
        'Rig segnati': 'Meno rigori segnati contro è meglio',
        'Falli commessi': 'Meno falli commessi è meglio',
        'Errori': 'Meno errori commessi è meglio'
    }
    
    CRITERI_MASSIMIZZAZIONE = {
        'Altezza (cm)': 'Più altezza è meglio',
        'Partite giocate': 'Più partite è meglio',
        'Minuti giocati': 'Più minuti giocati è meglio',
        'Partite da titolare': 'Più partite giocate da titolare è meglio',
        'Partite completate': 'Più partite completate è meglio',
        'PSxG+/-': 'Più differenza positiva tra i PSxG e i goal effettivamente subiti è meglio',
        '% compl. Lanci': 'Più precisione nei lanci è meglio',
        '% cross parati': 'Più cross parati in rapporto a quelli affrontati è meglio',
        '% parate': 'Più parate in rapporto ai tiri in porta subiti è meglio',
        'Porta Inviolata': 'Più partite senza subire goal è meglio',
        '% PI': 'Più porte inviolate in rapporto alle partite giocate è meglio',
        'Rig parati': 'Più rigori parati è meglio',
        'Rig sbagliati': 'Più rigori sbagliati contro è meglio',
        '% parate su rig': 'Più rigori parati in rapporto a quelli tirati è meglio',
        'Intercetti': 'Più intercetti effettuati è meglio',
        '% cntrs vinti': 'Più contrasti vinti in rapporto a quelli effettuati è meglio',
        'Recuperi': 'Più recuperi effettuati è meglio',
        '% duelli aerei vinti': 'Più duelli aerei vinti in rapporto a quelli effettuati è meglio',
        'Pass. Prg': 'Più passaggi progressivi effettuati è meglio',
        'Tkl+Int': 'Più tackle ed intercetti effettuati è meglio',
        'Salvataggi': 'Più salvataggi effettuati è meglio',
        '% compl. Passaggi': 'Più passaggi completati in rapporto a quelli tentati è meglio',
        '% compl. Passaggi lunghi': 'Più passaggi lunghi completati in rapporto a quelli tentati è meglio',
        'Conduzioni ultimo terzo': 'Più conduzioni dentro ultimo terzo di campo è meglio',
        'Conduzioni in area': 'Più conduzioni dentro area avversaria è meglio',
        'Pass. Prg ricevuti': 'Più passaggi progressivi ricevuti è meglio',
        '% compl. Pass. Brevi': 'Più passaggi brevi completati in rapporto a quelli tentati è meglio',
        '% compl. Pass. Medi': 'Più passaggi medi completati in rapporto a quelli effettuati è meglio',
        '% compl. Pass. Lunghi': 'Più passaggi lunghi completati in rapporto a quelli tentati è meglio',
        'xA': 'Più expected assist è meglio',
        'Filtranti': 'Più passaggi filtranti effettuati è meglio',
        'Tiri': 'Più tiri tentati è meglio',
        '% TiP': 'Più tiri in porta in rapporto a quelli tentati è meglio',
        'Rigori': 'Più rigori calciati è meglio',
        'xG': 'Più expected goals è meglio',
        'npxG': 'Più non-penalty expected goals è meglio',
        'npxG/Sh': 'Più non-penalty expected goals per tiro è meglio'
    }
    
    def __init__(self):
        self.datasets = {}
        self.risultati_analisi = []
        self.load_data()
        
    def load_data(self):
        """Carica i dataset dei giocatori"""
        try:
            self.datasets['portiere'] = pd.read_excel('C:/Users/azald/Desktop/tesi/algoritmo/portieri.xlsx')
            self.datasets['difensore'] = pd.read_excel('C:/Users/azald/Desktop/tesi/algoritmo/difensori.xlsx')
            self.datasets['centrocampista'] = pd.read_excel('C:/Users/azald/Desktop/tesi/algoritmo/centrocampisti.xlsx')
            self.datasets['attaccante'] = pd.read_excel('C:/Users/azald/Desktop/tesi/algoritmo/attaccanti.xlsx')
            
            print("=== DATASET CARICATI ===")
            for role, df in self.datasets.items():
                print(f"{role.capitalize()}: {len(df)} giocatori")
            print(f"Totale: {sum(len(df) for df in self.datasets.values())} giocatori")
        except Exception as e:
            print(f"Errore nel caricamento dei dati: {e}")
            raise
            
    def normalizza_criterio(self, series: pd.Series, nome_colonna: str, tipo_normalizzazione: str) -> pd.Series:
        """Normalizza una serie numerica tra 0 e 1"""
        col_min = series.min()
        col_max = series.max()
        
        if col_max == col_min:
            return pd.Series([0.5] * len(series), index=series.index)
        
        if tipo_normalizzazione == 'max':
            return (series - col_min) / (col_max - col_min)
        elif tipo_normalizzazione == 'min':
            return (col_max - series) / (col_max - col_min)
        else:
            raise ValueError("tipo_normalizzazione deve essere 'max' o 'min'")
    
    def calcola_moltiplicatore_bonus(self, punteggio: int) -> float:
        """Converte il punteggio (1-10) in moltiplicatore (1.01-1.10)"""
        return 1.0 + (punteggio * 0.01)
    
    def filtra_per_ruolo_e_piede(self, df: pd.DataFrame, ruolo_target: str, piede_target: str) -> pd.DataFrame:
        """Filtra il dataframe per ruolo specifico e piede preferito"""
        df_filtrato = df.copy()
        
        if ruolo_target != 'Tutti':
            df_filtrato = df_filtrato[df_filtrato['Ruolo'].str.contains(ruolo_target, na=False)]
        
        if piede_target != 'Tutti':
            if piede_target == 'dx':
                piede_values = ['dx', 'dx-sx']
            elif piede_target == 'sx':
                piede_values = ['sx', 'dx-sx']
            else:
                piede_values = [piede_target]
            df_filtrato = df_filtrato[df_filtrato['Piede preferito'].isin(piede_values)]
        
        return df_filtrato
    
    def estrai_valori_individuali(self, df: pd.DataFrame, variabile: str) -> List[str]:
        """Estrae i valori individuali da una colonna con valori multipli"""
        valori_individuali = set()
        delimitatori = ['-', ',', '/', ';', '&', '+', '|']
        
        for valore in df[variabile].dropna():
            valore_str = str(valore).strip()
            if valore_str:
                valori_trovati = [valore_str]
                
                for delimitatore in delimitatori:
                    nuovi_valori = []
                    for val in valori_trovati:
                        if delimitatore in val:
                            nuovi_valori.extend([v.strip() for v in val.split(delimitatore) if v.strip()])
                        else:
                            nuovi_valori.append(val)
                    valori_trovati = nuovi_valori
                
                for val in valori_trovati:
                    if val and val.strip():
                        valori_individuali.add(val.strip())
        
        return sorted(list(valori_individuali))
    
    def conta_giocatori_con_valore(self, df: pd.DataFrame, variabile: str, valore_target: str) -> int:
        """Conta quanti giocatori hanno un valore specifico"""
        count = 0
        for valore in df[variabile].dropna():
            valore_str = str(valore).strip()
            delimitatori = ['-', ',', '/', ';', '&', '+', '|']
            valori_nella_cella = [valore_str]
            
            for delimitatore in delimitatori:
                nuovi_valori = []
                for val in valori_nella_cella:
                    if delimitatore in val:
                        nuovi_valori.extend([v.strip() for v in val.split(delimitatore) if v.strip()])
                    else:
                        nuovi_valori.append(val)
                valori_nella_cella = nuovi_valori
            
            if valore_target in [v.strip() for v in valori_nella_cella]:
                count += 1
        
        return count
    
    def giocatore_ha_valore_bonus(self, valore_giocatore, valore_target: str) -> bool:
        """Verifica se un giocatore ha un valore specifico"""
        if pd.isna(valore_giocatore):
            return False
        
        valore_str = str(valore_giocatore).strip()
        delimitatori = ['-', ',', '/', ';', '&', '+', '|']
        valori_nella_cella = [valore_str]
        
        for delimitatore in delimitatori:
            nuovi_valori = []
            for val in valori_nella_cella:
                if delimitatore in val:
                    nuovi_valori.extend([v.strip() for v in val.split(delimitatore) if v.strip()])
                else:
                    nuovi_valori.append(val)
            valori_nella_cella = nuovi_valori
        
        return valore_target in [v.strip() for v in valori_nella_cella]
    
    def gestisci_valutazione_variabili_bonus(self, df_filtrato: pd.DataFrame) -> Dict:
        """Gestisce la valutazione delle variabili non numeriche che fungono da bonus"""
        variabili_bonus = [ 'Player specialities', 'PlayStyle', 'Lingua originale']
        bonus_valutati = {}
        
        for variabile in variabili_bonus:
            if variabile in df_filtrato.columns and not df_filtrato[variabile].isna().all():
                valori_disponibili = self.estrai_valori_individuali(df_filtrato, variabile)
                
                if not valori_disponibili:
                    continue
                
                print(f"\n=== VALUTAZIONE {variabile.upper()} ===")
                print(f"Vuoi valutare dei valori specifici per '{variabile}'?")
                print("0. No, continua senza valutare questa variabile")
                
                for i, valore in enumerate(valori_disponibili, 1):
                    count = self.conta_giocatori_con_valore(df_filtrato, variabile, valore)
                    print(f"{i}. {valore} ({count} giocatori)")
                
                print(f"\nInserisci i numeri dei valori da valutare (separati da virgola):")
                scelta_input = input().strip()
                
                if scelta_input != '0':
                    try:
                        selected_indices = [int(x.strip()) for x in scelta_input.split(',') if x.strip()]
                        
                        for idx in selected_indices:
                            if 1 <= idx <= len(valori_disponibili):
                                valore_nome = valori_disponibili[idx-1]
                                
                                while True:
                                    try:
                                        punteggio = int(input(f"Punteggio per '{valore_nome}' (1-10): ").strip())
                                        if 1 <= punteggio <= 10: 
                                            moltiplicatore = self.calcola_moltiplicatore_bonus(punteggio)
                                            if variabile not in bonus_valutati:
                                                bonus_valutati[variabile] = {}
                                            bonus_valutati[variabile][valore_nome] = moltiplicatore
                                            break
                                    except ValueError:
                                        print("Errore: inserisci un numero intero tra 1 e 10.")
                    
                    except ValueError:
                        print("Errore: inserisci solo numeri separati da virgola.")
        
        return bonus_valutati
            
    '''
    def applica_bonus_multipli(self, df: pd.DataFrame, bonus_valutati: Dict, ruolo_target) -> Tuple[pd.Series, Dict]:
        """Applica i moltiplicatori per le variabili bonus"""
        print(f"\n=== APPLICAZIONE MOLTIPLICATORI BONUS ===")
        punteggio_con_bonus = df['punteggio_finale'].copy()
        bonus_applicati_dettaglio = {}
        
        for variabile, valori_bonus in bonus_valutati.items():
            print(f"\n{variabile}:")
            bonus_applicati_dettaglio[variabile] = {}
            
            for valore_nome, moltiplicatore in valori_bonus.items():
                mask_bonus = df[variabile].apply(lambda x: self.giocatore_ha_valore_bonus(x, valore_nome))
                giocatori_con_bonus = mask_bonus.sum()

                if variabile == 'Ruolo':



                
                if giocatori_con_bonus > 0:
                    punteggio_con_bonus[mask_bonus] *= moltiplicatore
                    bonus_applicati_dettaglio[variabile][valore_nome] = giocatori_con_bonus
                    print(f"  '{valore_nome}' ({moltiplicatore:.2f}): applicato a {giocatori_con_bonus} giocatori")
        
        return punteggio_con_bonus, bonus_applicati_dettaglio
    '''  


    def applica_bonus_multipli(self, df: pd.DataFrame, bonus_valutati: Dict, ruolo_target: Optional[str] = None) -> Tuple[pd.Series, Dict]:
        """Applica i moltiplicatori per le variabili bonus"""
        print(f"\n=== APPLICAZIONE MOLTIPLICATORI BONUS ===")
        punteggio_con_bonus = df['punteggio_finale'].copy()
        bonus_applicati_dettaglio = {}

        # Logica moltiplicatore per Ruolo (solo se ruolo_target è specificato)
        if ruolo_target and 'Ruolo' in df.columns:
            df['moltiplicatore'] = 1.0
            for idx, row in df.iterrows():
                ruoli = [r.strip() for r in str(row['Ruolo']).split(',')]
                if len(ruoli) > 0 and ruolo_target == ruoli[0]:
                    df.at[idx, 'moltiplicatore'] = 1.1
                elif len(ruoli) > 1 and ruolo_target == ruoli[1]:
                    df.at[idx, 'moltiplicatore'] = 1.05
                elif len(ruoli) > 2 and ruolo_target == ruoli[2]:
                    df.at[idx, 'moltiplicatore'] = 1.02
                else:
                    df.at[idx, 'moltiplicatore'] = 1.0
            punteggio_con_bonus *= df['moltiplicatore']
            bonus_applicati_dettaglio['Ruolo_posizione'] = f"Moltiplicatore ruolo_target={ruolo_target} applicato"

        for variabile, valori_bonus in bonus_valutati.items():
            if variabile == 'Ruolo':
                continue  # Già gestito sopra
            print(f"\n{variabile}:")
            bonus_applicati_dettaglio[variabile] = {}

            for valore_nome, moltiplicatore in valori_bonus.items():
                mask_bonus = df[variabile].apply(lambda x: self.giocatore_ha_valore_bonus(x, valore_nome))
                giocatori_con_bonus = mask_bonus.sum()
                if giocatori_con_bonus > 0:
                    punteggio_con_bonus[mask_bonus] *= moltiplicatore
                    bonus_applicati_dettaglio[variabile][valore_nome] = giocatori_con_bonus
                    print(f"  '{valore_nome}' ({moltiplicatore:.2f}): applicato a {giocatori_con_bonus} giocatori")

        return punteggio_con_bonus, bonus_applicati_dettaglio

    def analizza_giocatore(self, numero_giocatore: int) -> Dict:
        """Esegue l'analisi completa per un singolo giocatore"""
        print(f"\n{'='*60}")
        print(f"ANALISI GIOCATORE {numero_giocatore}")
        print(f"{'='*60}")
        
        # Selezione ruolo generale
        print("\n=== SELEZIONE RUOLO GENERALE ===")
        print("1. Portiere")
        print("2. Difensore")
        print("3. Centrocampista")
        print("4. Attaccante")
        
        while True:
            scelta_ruolo = input("\nInserisci il numero del ruolo (1-4): ").strip()
            if scelta_ruolo in ['1', '2', '3', '4']:
                break
            print("Scelta non valida. Inserisci un numero da 1 a 4.")
        
        # Mapping ruolo
        ruolo_map = {'1': 'portiere', '2': 'difensore', '3': 'centrocampista', '4': 'attaccante'}
        role = ruolo_map[scelta_ruolo]
        df = self.datasets[role]
        
        # Estrai ruoli specifici disponibili
        if role == 'portiere':
            ruoli_disponibili = ['GK']
        else:
            acronimi_unici = sorted(
                set(
                    acronimo
                    for valore in df['Ruolo'].dropna().str.replace(',', ' ', regex=False)
                    for acronimo in valore.split()
                )
            )
            ruoli_disponibili = acronimi_unici
        
        # Selezione ruolo specifico
        print(f"\n=== SELEZIONE RUOLO SPECIFICO ({role.upper()}) ===")
        print("0. Tutti i ruoli")
        for i, ruolo in enumerate(sorted(ruoli_disponibili), 1):
            print(f"{i}. {ruolo}")
        
        while True:
            scelta_ruolo_specifico = input(f"\nInserisci il numero del ruolo specifico (0-{len(ruoli_disponibili)}): ").strip()
            if scelta_ruolo_specifico == '0':
                ruolo_target = 'Tutti'
                break
            try:
                idx = int(scelta_ruolo_specifico) - 1
                if 0 <= idx < len(ruoli_disponibili):
                    ruolo_target = sorted(ruoli_disponibili)[idx]
                    break
            except ValueError:
                pass
            print(f"Errore: inserisci un numero tra 0 e {len(ruoli_disponibili)}")
        
        # Selezione piede
        print(f"\n=== SELEZIONE PIEDE PREFERITO ===")
        piedi_disponibili = list(df['Piede preferito'].unique())
        print("0. Tutti i piedi")
        for i, piede in enumerate(sorted(piedi_disponibili), 1):
            count = len(df[df['Piede preferito'] == piede])
            print(f"{i}. {piede} ({count} giocatori)")
        
        while True:
            scelta_piede = input(f"\nInserisci il numero del piede (0-{len(piedi_disponibili)}): ").strip()
            if scelta_piede == '0':
                piede_target = 'Tutti'
                break
            try:
                idx = int(scelta_piede) - 1
                if 0 <= idx < len(piedi_disponibili):
                    piede_target = sorted(piedi_disponibili)[idx]
                    break
            except ValueError:
                pass
            print(f"Errore: inserisci un numero tra 0 e {len(piedi_disponibili)}")
        
        # Applica filtri
        df_filtrato = self.filtra_per_ruolo_e_piede(df, ruolo_target, piede_target)
        
        if df_filtrato.empty:
            print(f"\nNessun giocatore trovato con i filtri selezionati.")
            return None
        
        print(f"\n=== GIOCATORI FILTRATI ===")
        print(f"Ruolo: {ruolo_target}")
        print(f"Piede: {piede_target}")
        print(f"Giocatori trovati: {len(df_filtrato)}")
        
        # Selezione criteri numerici
        print("\n=== SELEZIONE CRITERI NUMERICI ===")
        colonne_numeriche = [col for col in df_filtrato.columns if col not in 
                           ['Pos.','Giocatore', 'Nazione', 'Squadra', 'Ruolo', 
                            'Player specialities','PlayStyle', 'Piede preferito', 
                            'VdM', 'Lingua originale','Gruppo culturale', 'Lanci tentati',
                            'Passaggi tentati','Calci di rinvio tentati', 'Cross affrontati',
                            'Tiri in porta subiti','Rig tent','Cntrs (giocatori)','Pass. Brevi tent.', 'Pass. Medi tent.', 'Pass. Lunghi tent.']] 

        
        for i, col in enumerate(colonne_numeriche, 1):
            tipo_criterio = ""
            if col in self.CRITERI_MINIMIZZAZIONE:
                tipo_criterio = f" [MIN]"
            elif col in self.CRITERI_MASSIMIZZAZIONE:
                tipo_criterio = f" [MAX]"
            print(f"{i}. {col}{tipo_criterio}")
        
        print(f"\nInserisci i numeri dei criteri da analizzare (separati da virgola):")
        
        while True:
            user_input = input().strip()
            try:
                selected_indices = [int(x.strip()) for x in user_input.split(',') if x.strip()]
                if all(1 <= i <= len(colonne_numeriche) for i in selected_indices):
                    break
            except ValueError:
                pass
            print("Errore: inserisci numeri validi separati da virgola.")
        
        selected_columns = [colonne_numeriche[i-1] for i in selected_indices]
        print(f"\nCriteri numerici selezionati: {selected_columns}")
        
        # Gestione variabili bonus
        bonus_valutati = self.gestisci_valutazione_variabili_bonus(df_filtrato)
        
        # Preparazione dataframe
        all_columns = selected_columns + ['VdM', 'Giocatore', 'Squadra', 'Ruolo', 'Piede preferito']
        variabili_bonus_disponibili = ['Player specialities', 'PlayStyle', 'Lingua originale', 'Gruppo culturale']
        for var_bonus in variabili_bonus_disponibili:
            if var_bonus in df_filtrato.columns:
                all_columns.append(var_bonus)
        
        selected_df = df_filtrato[all_columns].copy()
        
        # Assegnazione pesi
        print(f"\n=== ASSEGNAZIONE PESI CRITERI NUMERICI ===")
        weights_raw = {}
        normalizzazioni = {}
        
        for col in selected_columns:
            # Normalizzazione
            if col in self.CRITERI_MINIMIZZAZIONE:
                selected_df[col + '_norm'] = self.normalizza_criterio(selected_df[col], col, 'min')
                normalizzazioni[col] = 'min'
                tipo_info = " [MIN]"
            elif col in self.CRITERI_MASSIMIZZAZIONE:
                selected_df[col + '_norm'] = self.normalizza_criterio(selected_df[col], col, 'max')
                normalizzazioni[col] = 'max'
                tipo_info = " [MAX]"
            else:
                print(f"\nDecidi se vuoi massimizzare o minimizzare {col}.")
                print("1. Massimizza")
                print("2. Minimizza")
                info = input("Inserisci 1 o 2: ").strip()
                if info == '1':
                    selected_df[col + '_norm'] = self.normalizza_criterio(selected_df[col], col, 'max')
                    normalizzazioni[col] = 'max'
                    tipo_info = " [MAX]"
                else:
                    selected_df[col + '_norm'] = self.normalizza_criterio(selected_df[col], col, 'min')
                    normalizzazioni[col] = 'min'
                    tipo_info = " [MIN]"
            
            # Assegnazione peso
            while True:
                try:
                    peso = int(input(f"Punteggio per '{col}'{tipo_info} (1-10): ").strip())
                    if 1 <= peso <= 10:
                        weights_raw[col] = peso
                        break
                except ValueError:
                    pass
                print("Errore: inserisci un numero intero tra 1 e 10.")
        
        # Normalizzazione pesi
        total_weight = sum(weights_raw.values())
        weights_numeric = {col: peso/total_weight for col, peso in weights_raw.items()}
        
        # Budget per questo giocatore
        #while True:
        #    try:
        #        budget = float(input(f"\nInserisci il budget per il giocatore {numero_giocatore} (in milioni): ").strip()) * 1e6
        #        if budget <= budget_totale:
        #            break
        #        print(f"Errore: il budget supera il totale disponibile ({budget_totale/1e6:.1f}M€)")
        #    except ValueError:
        #        print("Errore: inserisci un numero valido.")
        
        #selected_budget_df = selected_df[selected_df['VdM'] <= budget].copy()
        
        selected_budget_df = selected_df.copy()

        #if selected_budget_df.empty:
        #    print(f"Nessun giocatore trovato con budget di {budget/1e6:.1f} milioni.")
        #    return None
        #
        #print(f"\nTrovati {len(selected_budget_df)} giocatori nel budget.")
        
        # Calcolo punteggio
        punteggio_numerico = sum(selected_budget_df[col + '_norm'] * weights_numeric[col] 
                                for col in selected_columns)
        selected_budget_df["punteggio_finale"] = punteggio_numerico
        
        # Applicazione bonus
        if bonus_valutati:
            punteggio_con_bonus, _ = self.applica_bonus_multipli(selected_budget_df, bonus_valutati, ruolo_target)
            selected_budget_df["punteggio_finale"] = punteggio_con_bonus
        
        result_df = selected_budget_df.sort_values(by='punteggio_finale', ascending=False)
        
        # Preparazione risultati
        risultato = {
            'numero_giocatore': numero_giocatore,
            'ruolo_generale': role,
            'ruolo_specifico': ruolo_target,
            'piede': piede_target,
            #'budget': budget,
            'criteri': selected_columns,
            'pesi': weights_raw,
            'bonus': bonus_valutati,
            'risultati': result_df.head(20).copy(),
            'normalizzazioni': normalizzazioni
        }
        
        # Mostra top 10
        print(f"\n=== TOP 10 GIOCATORI (Scelta {numero_giocatore}) ===")
        display_cols = ['Giocatore', 'Squadra', 'Ruolo', 'VdM', 'punteggio_finale']
        result_display = result_df[display_cols].head(10).copy()
        result_display['VdM_M€'] = (result_display['VdM'] / 1e6).round(1)
        result_display = result_display.drop('VdM', axis=1)
        result_display['punteggio_finale'] = result_display['punteggio_finale'].round(4)
        print(result_display)
        
        return risultato
    
    def salva_risultati_completi(self):
        """Salva tutti i risultati in file CSV separati"""
        #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # CSV riassuntivo di tutte le scelte
        summary_data = []
        
        for analisi in self.risultati_analisi:
            # Salva top 20 per ogni scelta
            filename = f"C:/Users/azald/Desktop/tesi/algoritmo/risultati_giocatore_{analisi['numero_giocatore']}.csv"
            
            # Prepara dati per CSV
            df_export = analisi['risultati'].copy()
            df_export['scelta_numero'] = analisi['numero_giocatore']
            df_export['ruolo_filtro'] = analisi['ruolo_specifico']
            df_export['piede_filtro'] = analisi['piede']
            #df_export['budget_max'] = analisi['budget'] / 1e6
            df_export['VdM_milioni'] = df_export['VdM'] / 1e6
            
            # Riordina colonne
            cols_order = ['scelta_numero', 'Giocatore', 'Squadra', 'Ruolo', 'ruolo_filtro', 
                         'Piede preferito', 'piede_filtro', 'VdM_milioni', 'budget_max', 
                         'punteggio_finale']
            
            # Aggiungi criteri utilizzati
            for criterio in analisi['criteri']:
                if criterio in df_export.columns:
                    cols_order.append(criterio)
            
            # Aggiungi colonne bonus se presenti
            for col in df_export.columns:
                if col not in cols_order and col not in [f"{criterio}_norm" for criterio in analisi['criteri']] and col != 'VdM':
                    cols_order.append(col)
            
            df_export = df_export[[col for col in cols_order if col in df_export.columns]]
            df_export.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"Salvato: {filename}")
            
            # Aggiungi al summary
            best_player = analisi['risultati'].iloc[0]
            summary_data.append({
                'Scelta': analisi['numero_giocatore'],
                'Ruolo': analisi['ruolo_generale'],
                'Ruolo_Specifico': analisi['ruolo_specifico'],
                'Piede': analisi['piede'],
                #'Budget_M€': analisi['budget'] / 1e6,
                'Miglior_Giocatore': best_player['Giocatore'],
                'Squadra': best_player['Squadra'],
                'Prezzo_M€': best_player['VdM'] / 1e6,
                'Punteggio': best_player['punteggio_finale'],
                'Criteri_Usati': ', '.join(analisi['criteri'][:5])  # Primi 5 criteri
            })
        
        # Salva summary
        summary_df = pd.DataFrame(summary_data)
        summary_filename = f"C:/Users/azald/Desktop/tesi/algoritmo/riepilogo_analisi.csv"
        summary_df.to_csv(summary_filename, index=False, encoding='utf-8-sig')
        print(f"\nSalvato riepilogo: {summary_filename}")
        
        # File combinato con tutti i top 20
        all_results = []
        for analisi in self.risultati_analisi:
            df_temp = analisi['risultati'].copy()
            df_temp['scelta_numero'] = analisi['numero_giocatore']
            df_temp['Ruolo'] = analisi['ruolo_generale']
            all_results.append(df_temp)
        
        if all_results:
            combined_df = pd.concat(all_results, ignore_index=True)
            combined_df['VdM_milioni'] = combined_df['VdM'] / 1e6
            combined_filename = f"C:/Users/azald/Desktop/tesi/algoritmo/tutti_risultati_top20.csv"
            combined_df_red = combined_df[['scelta_numero','Ruolo','Giocatore', 'punteggio_finale', 'VdM_milioni']]
            combined_df_red.to_csv(combined_filename, index=False, encoding='utf-8-sig')
            print(f"Salvato file combinato: {combined_filename}")
        
        return summary_df, combined_df_red
    
    
    '''
    def ottimizzazione(self, data, budget):

        m = Model("multiple_choice_knapsack")
        # Variabili binarie: x_giocatore = 1 se selezionato
        x = {}
        for i, row in data.iterrows():
            x[i] = m.addVar(vtype=GRB.BINARY, name=row["Giocatore"])

        # Vincolo di budget
        m.addConstr(sum(row["VdM_milioni"] * x[i] for i, row in data.iterrows()) <= budget, "Budget")

        # Vincoli multiple-choice (uno per ogni acquisto_numero)
        for g, group in data.groupby("scelta_numero"):
            m.addConstr(sum(x[i] for i in group.index) <= 1, f"group_{g}")

        # Funzione obiettivo: massimizza il punteggio
        m.setObjective(sum(row["punteggio_finale"] * x[i] for i, row in data.iterrows()), GRB.MAXIMIZE)

        # Ottimizza
        m.optimize()

        # Stampa soluzione
        if m.status == GRB.OPTIMAL:
            print(f"Valore ottimo: {m.objVal}")
            for i, row in data.iterrows():
                if x[i].X > 0.5:
                    print(f"Selezionato: {row['Giocatore']} ({row['Ruolo']}, costo={row['VdM_milioni']}, punteggio={row['punteggio_finale']})")

            print(f"Costo totale: {sum(row['VdM_milioni'] * x[i].X for i, row in data.iterrows())}M€")
    ''' 

    def ottimizzazione(self, data, budget):
        # G: insieme degli acquisti (gruppi)

        m = Model("Football_Team_Optimization")

        G = data["scelta_numero"].unique()

        # I(g): per ogni gruppo g, insieme dei giocatori eleggibili
        I_g = {}
        for g in G:
            I_g[g] = data[data["scelta_numero"] == g]["Giocatore"].tolist()

        # I: insieme di tutti i giocatori
        I = data["Giocatore"].tolist()

        # === Modello ===
        m = Model("multiple_choice_knapsack_overlapping")

        # Variabili decisionali: x_{i,g} = 1 se giocatore i è selezionato per acquisto g
        x = {}
        for g in G:
            for i in I_g[g]:
                x[(i, g)] = m.addVar(vtype=GRB.BINARY)

        # === VINCOLI ===

        m.addConstr(sum(data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)]["VdM_milioni"].iloc[0]*x[(i,g)] for g in G for i in I_g[g]) <= budget, "Budget_totale")

        # 2. Vincolo: al massimo un giocatore per acquisto
        for g in G:
            m.addConstr(
                sum(x[(i, g)] for i in I_g[g]) == 1, 
                f"max_one_per_acquisto_{g}"
            )

        # 3. Vincolo: un giocatore può essere selezionato al massimo una volta
        for i in I:
            m.addConstr(sum(x[(i, g)] for g in G if i in I_g[g]) <= 1, f"max_one_per_giocatore_{i}")

        # === FUNZIONE OBIETTIVO ===
        obj = sum(data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)]["punteggio_finale"].iloc[0] * x[(i, g)] for g in G for i in I_g[g])

        m.setObjective(obj, GRB.MAXIMIZE)

        #m.write('tesisti/azaldi/model.lp')
        m.setParam('OutputFlag', 0)  

        # === OTTIMIZZAZIONE ===
        print("Avvio ottimizzazione...")
        m.optimize()

        # === RISULTATI ===
        if m.status == GRB.OPTIMAL:
            print(f"\n{'='*50}")
            print(f"SOLUZIONE OTTIMA TROVATA")
            print(f"{'='*50}")
            print(f"Valore obiettivo: {m.objVal:.2f}")
            
            
            # Mostra giocatori selezionati ordinati per acquisto
            print(f"\n{'='*50}")
            print("GIOCATORI SELEZIONATI:")
            print(f"{'='*50}")

            for g in G:
                for i in I_g[g]:
                    if x[(i, g)].X > 0.5:
                        row = data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)].iloc[0]
                        print(f"Acquisto {g}: {i} ({row['Ruolo']}) - Costo: {row['VdM_milioni']:.1f}M€, Punteggio: {row['punteggio_finale']:.4f}")
            


            
            
        elif m.status == GRB.INFEASIBLE:
            print("PROBLEMA INFEASIBLE!")
            print("Il problema non ha soluzioni ammissibili.")
            print("Possibili cause:")
            print("- Budget troppo basso")
            print("- Vincoli troppo restrittivi")
            print("- Errori nei dati")

        elif m.status == GRB.UNBOUNDED:
            print("PROBLEMA UNBOUNDED!")
            print("La funzione obiettivo può crescere indefinitamente.")

        else:
            print(f"Ottimizzazione terminata con status: {m.status}")



    def ottimizzazione_budget(self,data,budget):

        m = Model("Football_Team_Optimization")

        G = data["scelta_numero"].unique()

        # I(g): per ogni gruppo g, insieme dei giocatori eleggibili
        I_g = {}
        for g in G:
            I_g[g] = data[data["scelta_numero"] == g]["Giocatore"].tolist()

        # I: insieme di tutti i giocatori
        I = data["Giocatore"].tolist()

        # === Modello ===
        m = Model("multiple_choice_knapsack_overlapping")

        # Variabili decisionali: x_{i,g} = 1 se giocatore i è selezionato per acquisto g
        x = {}
        for g in G:
            for i in I_g[g]:
                x[(i, g)] = m.addVar(vtype=GRB.BINARY)

        b = {}
        for g in G:
            b[g] = m.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"budget_acquisto_{g}")

        # === VINCOLI ===
        for g in G:
            m.addConstr(sum(data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)]["VdM_milioni"].iloc[0]*x[(i,g)] for i in I_g[g]) <= b[g], "Budget_totale")
        m.addConstr(sum(b[g] for g in G) <= budget, "Budget_totale_insieme")
        # 2. Vincolo: al massimo un giocatore per acquisto
        for g in G:
            m.addConstr(
                sum(x[(i, g)] for i in I_g[g]) == 1, 
                f"max_one_per_acquisto_{g}"
            )

        # 3. Vincolo: un giocatore può essere selezionato al massimo una volta
        for i in I:
            m.addConstr(sum(x[(i, g)] for g in G if i in I_g[g]) <= 1, f"max_one_per_giocatore_{i}")

        # === FUNZIONE OBIETTIVO ===
        obj = sum(data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)]["punteggio_finale"].iloc[0] * x[(i, g)] for g in G for i in I_g[g])

        m.setObjective(obj, GRB.MAXIMIZE)

        #m.write('tesisti/azaldi/model_budget.lp')
        m.setParam('OutputFlag', 0)  

        # === OTTIMIZZAZIONE ===
        print("\n\n=== Ottimizzazione con budget variabile per acquisto ===")
        print("Avvio ottimizzazione...")
        m.optimize()

        # === RISULTATI ===
        if m.status == GRB.OPTIMAL:
            print(f"\n{'='*50}")
            print(f"SOLUZIONE OTTIMA TROVATA")
            print(f"{'='*50}")
            print(f"Valore obiettivo: {m.objVal:.2f}")
            
            
            # Mostra giocatori selezionati ordinati per acquisto
            print(f"\n{'='*50}")
            print("GIOCATORI SELEZIONATI:")
            print(f"{'='*50}")

            for g in G:
                for i in I_g[g]:
                    if x[(i, g)].X > 0.5:
                        row = data[(data['scelta_numero'] == g) & (data["Giocatore"] == i)].iloc[0]
                        print(f"Acquisto {g}: {i} ({row['Ruolo']}) - Costo: {row['VdM_milioni']:.1f}M€, Punteggio: {row['punteggio_finale']:.4f}")
            


            
            
        elif m.status == GRB.INFEASIBLE:
            print("PROBLEMA INFEASIBLE!")
            print("Il problema non ha soluzioni ammissibili.")
            print("Possibili cause:")
            print("- Budget troppo basso")
            print("- Vincoli troppo restrittivi")
            print("- Errori nei dati")

        elif m.status == GRB.UNBOUNDED:
            print("PROBLEMA UNBOUNDED!")
            print("La funzione obiettivo può crescere indefinitamente.")

        else:
            print(f"Ottimizzazione terminata con status: {m.status}")

class MultiPlayerAnalysisSystem:
    """Sistema principale per l'analisi di più giocatori"""
    
    def __init__(self):
        self.analyzer = PlayerAnalyzer()
        self.num_giocatori = 0
        self.budget_totale = 0
        
    def run(self):
        """Esegue il sistema di analisi completo"""
        print("\n" + "="*60)
        print("SISTEMA DI ANALISI MULTI-GIOCATORE")
        print("="*60)
        
        # Chiedi numero di giocatori
        while True:
            try:
                self.num_giocatori = int(input("\nQuanti giocatori vuoi acquistare? (1-11): ").strip())
                if 1 <= self.num_giocatori <= 11:
                    break
                print("Errore: inserisci un numero tra 1 e 11.")
            except ValueError:
                print("Errore: inserisci un numero valido.")
        
        # Chiedi budget totale
        while True:
            try:
                self.budget_totale = float(input("\nQual è il budget totale disponibile (in milioni)? ").strip()) * 1e6
                if self.budget_totale > 0:
                    break
                print("Errore: il budget deve essere maggiore di 0.")
            except ValueError:
                print("Errore: inserisci un numero valido.")
        
        print(f"\n=== CONFIGURAZIONE ANALISI ===")
        print(f"Giocatori da acquistare: {self.num_giocatori}")
        print(f"Budget totale: {self.budget_totale/1e6:.1f}M€")
        print(f"Budget medio per giocatore: {(self.budget_totale/self.num_giocatori)/1e6:.1f}M€")
        
        
        # Analizza ogni giocatore
        for i in range(1, self.num_giocatori + 1):
            print(f"\n{'='*60}")
            print(f"GIOCATORE {i} di {self.num_giocatori}")
            #print(f"Budget rimanente totale: {budget_rimanente/1e6:.1f}M€")
            #print(f"Budget medio per giocatori rimanenti: {(budget_rimanente/(self.num_giocatori-i+1))/1e6:.1f}M€")
            print(f"{'='*60}")
            
            risultato = self.analyzer.analizza_giocatore(i)
            
            if risultato:
                self.analyzer.risultati_analisi.append(risultato)
                #budget_rimanente -= risultato['budget']
                
                print(f"\n=== RIEPILOGO SCELTA {i} ===")
                best = risultato['risultati'].iloc[0]
                print(f"Miglior giocatore: {best['Giocatore']} ({best['Squadra']})")
                print(f"Prezzo consigliato: {best['VdM']/1e6:.1f}M€")
                #print(f"Budget utilizzato: {risultato['budget']/1e6:.1f}M€")
                #print(f"Budget rimanente: {budget_rimanente/1e6:.1f}M€")
                
                if i < self.num_giocatori:
                    input("\nPremi INVIO per continuare con il prossimo giocatore...")
            else:
                print(f"Analisi del giocatore {i} non completata.")
                retry = input("Vuoi riprovare? (s/n): ").strip().lower()
                if retry == 's':
                    i -= 1  # Riprova lo stesso giocatore
                    continue
        
        # Mostra riepilogo finale
        #self.analyzer.mostra_riepilogo_finale()
        
        # Salva tutti i risultati
        print("\n=== SALVATAGGIO RISULTATI ===")
        summary, data_opt = self.analyzer.salva_risultati_completi()
        
        #print("\n=== ANALISI COMPLETATA ===")
        #print(f"Sono stati generati i seguenti file:")
        #print(f"- Un file CSV per ogni giocatore con i top 20 candidati")
        #print(f"- Un file di riepilogo con i migliori giocatori per ogni scelta")
        #print(f"- Un file combinato con tutti i risultati")

        print("\n=== OTTIMIZZAZIONE SQUADRA ===")
        print(f"Budget totale: {self.budget_totale/1e6:.1f}M€")
        self.analyzer.ottimizzazione(data_opt, self.budget_totale/1e6)
        self.analyzer.ottimizzazione_budget(data_opt, self.budget_totale/1e6)
        
        # Chiedi se vuole fare una nuova analisi
        print("\n=== OPZIONI FINALI ===")
        print("1. Nuova analisi completa")
        print("2. Esci")
        
        scelta = input("\nCosa vuoi fare? (1-2): ").strip()
        if scelta == '1':
            # Reset e riavvia
            self.__init__()
            self.run()
        else:
            print("\nGrazie per aver utilizzato il sistema di analisi!")
            print("Arrivederci!")


def main():
    """Funzione principale per avviare il sistema"""
    try:
        system = MultiPlayerAnalysisSystem()
        system.run()
    except KeyboardInterrupt:
        print("\n\nProgramma interrotto dall'utente.")
    except Exception as e:
        print(f"\nErrore critico: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
