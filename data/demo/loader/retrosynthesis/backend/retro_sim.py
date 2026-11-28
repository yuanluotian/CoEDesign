import re
import time
import numpy as np
import pandas as pd
from itertools import chain
import rdkit.Chem as Chem
from rdkit import DataStructs
import rdkit.Chem.AllChem as AllChem
from rdkit.Chem.rdchem import ChiralType, BondType

# from parallel import parallel
# from tool import safe_canonicalize
from .generate_retro_templates import process_an_example


def safe_canonicalize(smi: str):
    try:
        mol = Chem.MolFromSmiles(smi)

        if mol is None:
            return None

        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

        canonical_smiles = Chem.MolToSmiles(
            mol,
            isomericSmiles=False,
        )

        if not canonical_smiles:
            return None

        return canonical_smiles

    except KeyboardInterrupt:
        print("anjsabkbaj")
        # 必须继续向外抛出
        raise

    except Exception:
        return None

def initialize_reactants_from_smiles(reactant_smiles):
    # Initialize reactants
    reactants = Chem.MolFromSmiles(reactant_smiles)
    Chem.AssignStereochemistry(reactants, flagPossibleStereoCenters=True)
    reactants.UpdatePropertyCache()
    # To have the product atoms match reactant atoms, we
    # need to populate the Isotope field, since this field
    # gets copied over during the reaction.
    [a.SetIsotope(i+1) for (i, a) in enumerate(reactants.GetAtoms())]
    return reactants

class rdchiralReactants():
    '''
    Class to store everything that should be pre-computed for a reactant mol
    so that library application is faster
    '''
    def __init__(self, reactant_smiles):
        # Keep original smiles, useful for reporting
        self.reactant_smiles = reactant_smiles  

        # Initialize into RDKit mol
        self.reactants = initialize_reactants_from_smiles(reactant_smiles)

        # Set isotope->atom dictionary
        # all reactant atoms must be mapped after initialization, so this is safe
        self.atoms_r = {a.GetIsotope(): a for a in self.reactants.GetAtoms()}

        # Create copy of molecule without chiral information, used with
        # RDKit's naive runReactants
        self.reactants_achiral = initialize_reactants_from_smiles(reactant_smiles)
        [a.SetChiralTag(ChiralType.CHI_UNSPECIFIED) for a in self.reactants_achiral.GetAtoms()]
        # TODO: strip bond chirality? 

        # Pre-list reactant bonds (for stitching broken products)
        self.bonds_by_isotope = [
            (b.GetBeginAtom().GetIsotope(), b.GetEndAtom().GetIsotope(), b) \
            for b in self.reactants.GetBonds()
        ]

def initialize_rxn_from_smarts(reaction_smarts):
    # Initialize reaction
    rxn = AllChem.ReactionFromSmarts(reaction_smarts)
    rxn.Initialize()
    if rxn.Validate()[1] != 0:
        raise ValueError('validation failed')

    unmapped = 700
    for rct in rxn.GetReactants():
        rct.UpdatePropertyCache()
        Chem.AssignStereochemistry(rct)
        # Fill in atom map numbers
        for a in rct.GetAtoms():
            if not a.HasProp('molAtomMapNumber'):
                a.SetIntProp('molAtomMapNumber', unmapped)
                unmapped += 1
    if unmapped > 800:
        raise ValueError('Why do you have so many unmapped atoms in the template reactants?')

    return rxn

def get_template_frags_from_rxn(rxn):
    # Copy reaction template so we can play around with isotopes
    for i, rct in enumerate(rxn.GetReactants()):
        if i == 0:
            template_r = rct
        else:
            template_r = AllChem.CombineMols(template_r, rct)
    for i, prd in enumerate(rxn.GetProducts()):
        if i == 0:
            template_p = prd
        else:
            template_p = AllChem.CombineMols(template_p, prd)
    return template_r, template_p

def template_atom_could_have_been_tetra(a, strip_if_spec=False):
    '''
    Could this atom have been a tetrahedral center?
    If yes, template atom is considered achiral and will not match a chiral rct
    If no, the tempalte atom is auxilliary and we should not use it to remove
    a matched reaction. For example, a fully-generalized terminal [C:1] 
    '''

    if a.HasProp('tetra_possible'):
        return a.GetBoolProp('tetra_possible')
    if a.GetDegree() < 3 or (a.GetDegree() == 3 and 'H' not in a.GetSmarts()):
        a.SetBoolProp('tetra_possible', False)
        if strip_if_spec: # Clear chiral tag in case improperly set
            a.SetChiralTag(ChiralType.CHI_UNSPECIFIED)
        return False 
    a.SetBoolProp('tetra_possible', True)
    return True 

class rdchiralReaction():
    '''
    Class to store everything that should be pre-computed for a reaction. This
    makes library application much faster, since we can pre-do a lot of work
    instead of doing it for every mol-template pair
    '''
    def __init__(self, reaction_smarts):
        # Keep smarts, useful for reporting
        self.reaction_smarts = reaction_smarts
        
        # Initialize - assigns stereochemistry and fills in missing rct map numbers
        self.rxn = initialize_rxn_from_smarts(reaction_smarts)

        # Combine template fragments so we can play around with isotopes
        self.template_r, self.template_p = get_template_frags_from_rxn(self.rxn)

        # Define molAtomMapNumber->atom dictionary for template rct and prd
        self.atoms_rt_map = {a.GetIntProp('molAtomMapNumber'): a \
            for a in self.template_r.GetAtoms() if a.HasProp('molAtomMapNumber')}
        self.atoms_pt_map = {a.GetIntProp('molAtomMapNumber'): a \
            for a in self.template_p.GetAtoms() if a.HasProp('molAtomMapNumber')}

        # Call template_atom_could_have_been_tetra to pre-assign value to atom
        [template_atom_could_have_been_tetra(a) for a in self.template_r.GetAtoms()]
        [template_atom_could_have_been_tetra(a) for a in self.template_p.GetAtoms()]

def parity4(data):
    '''
    Thanks to http://www.dalkescientific.com/writings/diary/archive/2016/08/15/fragment_parity_calculation.html
    '''
    if data[0] < data[1]:
        if data[2] < data[3]:
            if data[0] < data[2]:
                if data[1] < data[2]:
                    return 0 # (0, 1, 2, 3) 
                else:
                    if data[1] < data[3]:
                        return 1 # (0, 2, 1, 3) 
                    else:
                        return 0 # (0, 3, 1, 2) 
            else:
                if data[0] < data[3]:
                    if data[1] < data[3]:
                        return 0 # (1, 2, 0, 3) 
                    else:
                        return 1 # (1, 3, 0, 2) 
                else:
                    return 0 # (2, 3, 0, 1) 
        else:
            if data[0] < data[3]:
                if data[1] < data[2]:
                    if data[1] < data[3]:
                        return 1 # (0, 1, 3, 2) 
                    else:
                        return 0 # (0, 2, 3, 1) 
                else:
                    return 1 # (0, 3, 2, 1) 
            else:
                if data[0] < data[2]:
                    if data[1] < data[2]:
                        return 1 # (1, 2, 3, 0) 
                    else:
                        return 0 # (1, 3, 2, 0) 
                else:
                    return 1 # (2, 3, 1, 0) 
    else:
        if data[2] < data[3]:
            if data[0] < data[3]:
                if data[0] < data[2]:
                    return 1 # (1, 0, 2, 3) 
                else:
                    if data[1] < data[2]:
                        return 0 # (2, 0, 1, 3) 
                    else:
                        return 1 # (2, 1, 0, 3) 
            else:
                if data[1] < data[2]:
                    return 1 # (3, 0, 1, 2) 
                else:
                    if data[1] < data[3]:
                        return 0 # (3, 1, 0, 2) 
                    else:
                        return 1 # (3, 2, 0, 1) 
        else:
            if data[0] < data[2]:
                if data[0] < data[3]:
                    return 0 # (1, 0, 3, 2) 
                else:
                    if data[1] < data[3]:
                        return 1 # (2, 0, 3, 1) 
                    else:
                        return 0 # (2, 1, 3, 0) 
            else:
                if data[1] < data[2]:
                    if data[1] < data[3]:
                        return 0 # (3, 0, 2, 1) 
                    else:
                        return 1 # (3, 1, 2, 0) 
                else:
                    return 0 # (3, 2, 1, 0) 


def atom_chirality_matches(a_tmp, a_mol):
    '''
    Checks for consistency in chirality between a template atom and a molecule atom.

    Also checks to see if chirality needs to be inverted in copy_chirality
    '''
    if a_mol.GetChiralTag() == ChiralType.CHI_UNSPECIFIED:
        if a_tmp.GetChiralTag() == ChiralType.CHI_UNSPECIFIED:
            # vprint(3, 'atom {} is achiral & achiral -> match', a_mol.GetIsotope())
            return True # achiral template, achiral molecule -> match
        # What if the template was chiral, but the reactant isn't just due to symmetry?
        if not a_mol.HasProp('_ChiralityPossible'):
            # It's okay to make a match, as long as the product is achiral (even
            # though the product template will try to impose chirality)
            # vprint(3, 'atom {} is specified in template, but cant possibly be chiral in mol', a_mol.GetIsotope())
            return True

        # TODO: figure out if we want this behavior - should a chiral template
        # be applied to an achiral molecule? For the retro case, if we have
        # a retro reaction that requires a specific stereochem, return False;
        # however, there will be many cases where the reaction would probably work
        # vprint(3, 'atom {} is achiral in mol, but specified in template', a_mol.GetIsotope())
        return False
    if a_tmp.GetChiralTag() == ChiralType.CHI_UNSPECIFIED:
        # vprint(3, 'Reactant {} atom chiral, rtemplate achiral...', a_tmp.GetIsotope())
        if template_atom_could_have_been_tetra(a_tmp):
            # vprint(3, '...and that atom could have had its chirality specified! no_match')
            return False
        # vprint(3, '...but the rtemplate atom could not have had chirality specified, match anyway')
        return True

    isotopes_tmp = [a.GetIsotope() for a in a_tmp.GetNeighbors()]
    isotopes_mol = [a.GetIsotope() for a in a_mol.GetNeighbors()]

    # When there are fewer than 3 heavy neighbors, chirality is ambiguous...
    if len(isotopes_tmp) < 3 or len(isotopes_mol) < 3:
        return True

    # Degree of 3 -> remaining atom is a hydrogen, add to list
    if len(isotopes_tmp) < 4:
        isotopes_tmp.append(-1) # H
    if len(isotopes_mol) < 4:
        isotopes_mol.append(-1) # H

    try:
        # vprint(10, str(isotopes_tmp))
        # vprint(10, str(isotopes_mol))
        # vprint(10, str(a_tmp.GetChiralTag()))
        # vprint(10, str(a_mol.GetChiralTag()))
        only_in_src = [i for i in isotopes_tmp if i not in isotopes_mol][::-1] # reverse for popping
        only_in_mol = [i for i in isotopes_mol if i not in isotopes_tmp]
        if len(only_in_src) <= 1 and len(only_in_mol) <= 1:
            tmp_parity = parity4(isotopes_tmp)
            mol_parity = parity4([i if i in isotopes_tmp else only_in_src.pop() for i in isotopes_mol])
            # vprint(10, str(tmp_parity))
            # vprint(10, str(mol_parity))
            parity_matches = tmp_parity == mol_parity
            tag_matches = a_tmp.GetChiralTag() == a_mol.GetChiralTag()
            chirality_matches = parity_matches == tag_matches
            # vprint(2, 'Isotope {} chiral match? {}', a_tmp.GetIsotope(), chirality_matches)
            return chirality_matches
        else:
            # vprint(2, 'Isotope {} chiral match? Based on isotope lists, ambiguous -> True', a_tmp.GetIsotope())
            return True # ambiguous case, just return for now
            # TODO: fix this?

    except IndexError as e:
        # print(a_tmp.GetPropsAsDict())
        # print(a_mol.GetPropsAsDict())
        # print(a_tmp.GetChiralTag())
        # print(a_mol.GetChiralTag())
        # print(str(e))
        # print(str(isotopes_tmp))
        # print(str(isotopes_mol))
        raise KeyError('Pop from empty set - this should not happen!')

def copy_chirality(a_src, a_new):

    # Not possible to be a tetrahedral center anymore?
    if a_new.GetDegree() < 3:
        return 
    if a_new.GetDegree() == 3 and \
            any(b.GetBondType() != BondType.SINGLE for b in a_new.GetBonds()):
        return

    # vprint(3, 'For isotope {}, copying src {} chirality tag to new',
    #     a_src.GetIsotope(), a_src.GetChiralTag())
    # a_new.SetChiralTag(a_src.GetChiralTag())
    
    if not atom_chirality_matches(a_src, a_new):
        # vprint(3, 'For isotope {}, inverting chirality', a_new.GetIsotope())
        a_new.InvertChirality()

def canonicalize_outcome_smiles(outcome):
    # Uniquify via SMILES string - a little sloppy
    # Need a full SMILES->MOL->SMILES cycle to get a true canonical string
    # also, split by '.' and sort when outcome contains multiple molecules
    smiles = Chem.MolToSmiles(outcome, True)
    outcome = Chem.MolFromSmiles(smiles)
    if outcome is None:
        # vprint(1, '~~ could not parse self?')
        # vprint(1, 'Attempted SMILES: {}', smiles)
        return None
    return  '.'.join(sorted(Chem.MolToSmiles(outcome, True).split('.')))

def combine_enantiomers_into_racemic(final_outcomes):
    '''
    If two products are identical except for an inverted CW/CCW or an
    opposite cis/trans, then just strip that from the product. Return
    the achiral one instead.
    
    This is not very sophisticated, since the chirality could affect the bond
    order and thus the canonical SMILES. But, whatever. It also does not look
    to invert multiple stereocenters at once
    '''

    for smiles in list(final_outcomes)[:]:
        # Look for @@ tetrahedral center
        for match in re.finditer(r'@@', smiles):
            smiles_inv = '%s@%s' % (smiles[:match.start()], smiles[match.end():])
            if smiles_inv in final_outcomes:
                final_outcomes.remove(smiles)
                final_outcomes.remove(smiles_inv)
                # Re-parse smiles so that hydrogens can become implicit
                smiles = smiles[:match.start()] + smiles[match.end():]
                outcome = Chem.MolFromSmiles(smiles)
                if outcome is None:
                    raise ValueError('Horrible mistake when fixing duplicate!')
                smiles = '.'.join(sorted(Chem.MolToSmiles(outcome, True).split('.')))
                final_outcomes.add(smiles)

        # Look for // or \\ trans bond
        # where [^=\.] is any non-double bond or period or slash
        for match in chain(re.finditer(r'(\/)([^=\.\\\/]+=[^=\.\\\/]+)(\/)', smiles), 
                re.finditer(r'(\\)([^=\.\\\/]+=[^=\.\\\/]+)(\\)', smiles)):
            # See if cis version is present in list of outcomes
            opposite = {'\\': '/', '/': '\\'}
            smiles_cis1 = '%s%s%s%s%s' % (smiles[:match.start()], 
                match.group(1), match.group(2), opposite[match.group(3)],
                smiles[match.end():]) 
            smiles_cis2 = '%s%s%s%s%s' % (smiles[:match.start()], 
                opposite[match.group(1)], match.group(2), match.group(3),
                smiles[match.end():])
            # Also look for equivalent trans
            smiles_trans2 = '%s%s%s%s%s' % (smiles[:match.start()], 
                opposite[match.group(1)], match.group(2), 
                opposite[match.group(3)], smiles[match.end():])
            # Kind of weird remove conditionals...
            remove = False
            if smiles_cis1 in final_outcomes:
                final_outcomes.remove(smiles_cis1)
                remove = True 
            if smiles_cis2 in final_outcomes:
                final_outcomes.remove(smiles_cis2)
                remove = True 
            if smiles_trans2 in final_outcomes and smiles in final_outcomes:
                final_outcomes.remove(smiles_trans2)
            if remove:
                final_outcomes.remove(smiles)
                smiles = smiles[:match.start()] + match.group(2) + smiles[match.end():]
                outcome = Chem.MolFromSmiles(smiles)
                if outcome is None:
                    raise ValueError('Horrible mistake when fixing duplicate!')
                smiles = '.'.join(sorted(Chem.MolToSmiles(outcome, True).split('.')))
                final_outcomes.add(smiles)
    return final_outcomes



def rdchiralRun(rxn, reactants, keep_isotopes=False, combine_enantiomers=True):
    '''
    rxn = rdchiralReaction (rdkit reaction + auxilliary information)
    reactants = rdchiralReactants (rdkit mol + auxilliary information)

    note: there is a fair amount of initialization (assigning stereochem), most
    importantly assigning isotope numbers to the reactant atoms. It is 
    HIGHLY recommended to use the custom classes for initialization.
    '''

    final_outcomes = set()

    # We need to keep track of what map numbers 
    # (i.e., isotopes) correspond to which atoms
    # note: all reactant atoms must be mapped, so this is safe
    atoms_r = reactants.atoms_r

    # Copy reaction template so we can play around with isotopes
    template_r, template_p = rxn.template_r, rxn.template_p

    # Get molAtomMapNum->atom dictionary for tempalte reactants and products
    atoms_rt_map = rxn.atoms_rt_map
    atoms_pt_map = rxn.atoms_pt_map

    ###############################################################################
    # Run naive RDKit on ACHIRAL version of molecules

    outcomes = rxn.rxn.RunReactants((reactants.reactants_achiral,))
    # vprint(2, 'Using naive RunReactants, {} outcomes', len(outcomes))
    if not outcomes:
        return []

    ###############################################################################

    for outcome in outcomes:
        ###############################################################################
        # Look for new atoms in products that were not in 
        # reactants (e.g., LGs for a retro reaction)
        # vprint(2, 'Processing {}', str([Chem.MolToSmiles(x, True) for x in outcome]))
        unmapped = 900
        for m in outcome:
            for a in m.GetAtoms():
                # Assign "map" number via isotope
                if not a.GetIsotope():
                    a.SetIsotope(unmapped)
                    unmapped += 1
        # vprint(2, 'Added {} map numbers to product', unmapped-900)
        ###############################################################################


        ###############################################################################
        # Check to see if reactants should not have been matched (based on chirality)

        # Define isotope -> reactant template atom map
        atoms_rt =  {a.GetIsotope(): atoms_rt_map[a.GetIntProp('old_mapno')] \
            for m in outcome for a in m.GetAtoms() if a.HasProp('old_mapno')}

        # Set isotopes of reactant template
        # note: this is okay to do within the loop, because ALL atoms must be matched
        # in the templates, so the isotopes will get overwritten every time
        # [a.SetIsotope(i) for (i, a) in atoms_rt.iteritems()]
        [a.SetIsotope(i) for (i, a) in atoms_rt.items()]

        # Make sure each atom matches
        if not all(atom_chirality_matches(atoms_rt[i], atoms_r[i]) for i in atoms_rt):
            # vprint(2, 'Chirality violated! Should not have gotten this match')
            continue
        # vprint(2, 'Chirality matches! Just checked with atom_chirality_matches')

        # Check bond chirality
        #TODO: add bond chirality considerations to exclude improper matches

        ###############################################################################



        ###############################################################################
        # Convert product(s) to single product so that all 
        # reactions can be treated as pseudo-intramolecular
        # But! check for ring openings mistakenly split into multiple
        # This can be diagnosed by duplicate map numbers (i.e., SMILES)

        isotopes = [a.GetIsotope() for m in outcome for a in m.GetAtoms() if a.GetIsotope()]
        if len(isotopes) != len(set(isotopes)): # duplicate?
            # vprint(1, 'Found duplicate isotopes in product - need to stitch')
            # need to do a fancy merge
            merged_mol = Chem.RWMol(outcome[0])
            merged_iso_to_id = {a.GetIsotope(): a.GetIdx() for a in outcome[0].GetAtoms() if a.GetIsotope()}
            for j in range(1, len(outcome)):
                new_mol = outcome[j]
                for a in new_mol.GetAtoms():
                    if a.GetIsotope() not in merged_iso_to_id:
                        merged_iso_to_id[a.GetIsotope()] = merged_mol.AddAtom(a)
                for b in new_mol.GetBonds():
                    bi = b.GetBeginAtom().GetIsotope()
                    bj = b.GetEndAtom().GetIsotope()
                    # vprint(10, 'stitching bond between {} and {} in stich has chirality {}, {}'.format(
                    #     bi, bj, b.GetStereo(), b.GetBondDir()
                    # ))
                    if not merged_mol.GetBondBetweenAtoms(
                            merged_iso_to_id[bi], merged_iso_to_id[bj]):
                        merged_mol.AddBond(merged_iso_to_id[bi],
                            merged_iso_to_id[bj], b.GetBondType())
                        merged_mol.GetBondBetweenAtoms(
                            merged_iso_to_id[bi], merged_iso_to_id[bj]
                        ).SetStereo(b.GetStereo())
                        merged_mol.GetBondBetweenAtoms(
                            merged_iso_to_id[bi], merged_iso_to_id[bj]
                        ).SetBondDir(b.GetBondDir())
            outcome = merged_mol.GetMol()
            # vprint(1, 'Merged editable mol, converted back to real mol, {}', Chem.MolToSmiles(outcome, True))
        else:
            new_outcome = outcome[0]
            for j in range(1, len(outcome)):
                new_outcome = AllChem.CombineMols(new_outcome, outcome[j])
            outcome = new_outcome
        # vprint(2, 'Converted all outcomes to single molecules')
        ###############################################################################




        ###############################################################################
        # Figure out which atoms were matched in the templates
        # atoms_rt and atoms_p will be outcome-specific.
        atoms_pt = {a.GetIsotope(): atoms_pt_map[a.GetIntProp('old_mapno')] \
            for a in outcome.GetAtoms() if a.HasProp('old_mapno')}
        atoms_p = {a.GetIsotope(): a for a in outcome.GetAtoms() if a.GetIsotope()}

        # Set isotopes of product template
        # note: this is okay to do within the loop, because ALL atoms must be matched
        # in the templates, so the isotopes will get overwritten every time
        # This makes it easier to check parity changes
        # [a.SetIsotope(i) for (i, a) in atoms_pt.iteritems()]
        [a.SetIsotope(i) for (i, a) in atoms_pt.items()]
        ###############################################################################



        ###############################################################################
        # Check for missing bonds. These are bonds that are present in the reactants,
        # not specified in the reactant template, and not in the product. Accidental
        # fragmentation can occur for intramolecular ring openings
        missing_bonds = []
        for (i, j, b) in reactants.bonds_by_isotope:
            if i in atoms_p and j in atoms_p:
                # atoms from reactant bond show up in product
                if not outcome.GetBondBetweenAtoms(atoms_p[i].GetIdx(), atoms_p[j].GetIdx()):
                    #...but there is not a bond in the product between those atoms
                    if i not in atoms_rt or j not in atoms_rt or not template_r.GetBondBetweenAtoms(atoms_rt[i].GetIdx(), atoms_rt[j].GetIdx()):
                        # the reactant template did not specify a bond between those atoms (e.g., intentionally destroy)
                        missing_bonds.append((i, j, b))
        if missing_bonds:
            # vprint(1, 'Product is missing non-reacted bonds that were present in reactants!')
            outcome = Chem.RWMol(outcome)
            rwmol_iso_to_id = {a.GetIsotope(): a.GetIdx() for a in outcome.GetAtoms() if a.GetIsotope()}
            for (i, j, b) in missing_bonds:
                outcome.AddBond(rwmol_iso_to_id[i], rwmol_iso_to_id[j])
                new_b = outcome.GetBondBetweenAtoms(rwmol_iso_to_id[i], rwmol_iso_to_id[j])
                new_b.SetBondType(b.GetBondType())
                new_b.SetBondDir(b.GetBondDir())
                new_b.SetIsAromatic(b.GetIsAromatic())
            outcome = outcome.GetMol()
        else:
            pass
            # vprint(3, 'No missing bonds')
        ###############################################################################


        # Now that we've fixed any bonds, connectivity is set. This is a good time
        # to udpate the property cache, since all that is left is fixing atom/bond
        # stereochemistry.
        try:
            outcome.UpdatePropertyCache()
        except ValueError as e: 
            # vprint(1, '{}, {}'.format(Chem.MolToSmiles(outcome, True), e))
            continue


        ###############################################################################
        # Correct tetra chirality in the outcome

        for a in outcome.GetAtoms():
            # Participants in reaction core (from reactants) will have old_mapno
            # Spectators present in reactants will have react_atom_idx
            # ...so new atoms will have neither!
            if not a.HasProp('old_mapno'):
                # Not part of the reactants template
                
                if not a.HasProp('react_atom_idx'):
                    # Atoms only appear in product template - their chirality
                    # should be properly instantiated by RDKit...hopefully...
                    # vprint(4, 'Atom {} created by product template, should have right chirality', a.GetIsotope())
                    pass
                else:
                    # vprint(4, 'Atom {} outside of template, copy chirality from reactants', a.GetIsotope())
                    copy_chirality(atoms_r[a.GetIsotope()], a)
            else:
                # Part of reactants and reaction core
                
                if template_atom_could_have_been_tetra(atoms_rt[a.GetIsotope()]):
                    # vprint(3, 'Atom {} was in rct template (could have been tetra)', a.GetIsotope())
                    
                    if template_atom_could_have_been_tetra(atoms_pt[a.GetIsotope()]):
                        # vprint(3, 'Atom {} in product template could have been tetra, too', a.GetIsotope())
                        
                        # Was the product template specified?
                        
                        if atoms_pt[a.GetIsotope()].GetChiralTag() == ChiralType.CHI_UNSPECIFIED:
                            # No, leave unspecified in product
                            # vprint(3, '...but it is not specified in product, so destroy chirality')
                            a.SetChiralTag(ChiralType.CHI_UNSPECIFIED)
                        
                        else:
                            # Yes
                            # vprint(3, '...and product is specified')
                            
                            # Was the reactant template specified?
                            
                            if atoms_rt[a.GetIsotope()].GetChiralTag() == ChiralType.CHI_UNSPECIFIED:
                                # No, so the reaction introduced chirality
                                # vprint(3, '...but reactant template was not, so copy from product template')
                                copy_chirality(atoms_pt[a.GetIsotope()], a)
                            
                            else:
                                # Yes, so we need to check if chirality should be preserved or inverted
                                # vprint(3, '...and reactant template was, too! copy from reactants')
                                copy_chirality(atoms_r[a.GetIsotope()], a)
                                if not atom_chirality_matches(atoms_pt[a.GetIsotope()], atoms_rt[a.GetIsotope()]):
                                    # vprint(3, 'but! reactant template and product template have opposite stereochem, so invert')
                                    a.InvertChirality()
                    
                    else:
                        # Reactant template chiral, product template not - the
                        # reaction is supposed to destroy chirality, so leave
                        # unspecified
                        # vprint(3, 'If reactant template could have been ' +
                        #     'chiral, but the product template could not, then we dont need ' +
                        #     'to worry about specifying product atom chirality')
                        pass

                else:
                    # vprint(3, 'Atom {} could not have been chiral in reactant template', a.GetIsotope())
                    
                    if not template_atom_could_have_been_tetra(atoms_pt[a.GetIsotope()]):
                        # vprint(3, 'Atom {} also could not have been chiral in product template', a.GetIsotope())
                        # vprint(3, '...so, copy chirality from reactant instead')
                        copy_chirality(atoms_r[a.GetIsotope()], a)
                    
                    else:
                        # vprint(3, 'Atom could/does have product template chirality!', a.GetIsotope())
                        # vprint(3, '...so, copy chirality from product template')
                        copy_chirality(atoms_pt[a.GetIsotope()], a)
                    
            # vprint(3, 'New chiral tag {}', a.GetChiralTag())
        # vprint(2, 'After attempting to re-introduce chirality, outcome = {}',
            # Chem.MolToSmiles(outcome, True))
        ###############################################################################


        ###############################################################################
        # Correct bond directionality in the outcome
        # TODO


        # Clear isotope
        if not keep_isotopes:
            [a.SetIsotope(0) for a in outcome.GetAtoms()]

        # Canonicalize
        smiles = canonicalize_outcome_smiles(outcome)
        if smiles is not None:
            final_outcomes.add(smiles)

    ###############################################################################
    # One last fix for consolidating multiple stereospecified products...
    if combine_enantiomers:
        final_outcomes = combine_enantiomers_into_racemic(final_outcomes)
    ###############################################################################

    return list(final_outcomes)

# similarity_metric = DataStructs.BulkTanimotoSimilarity # BulkDiceSimilarity or BulkTanimotoSimilarity
# similarity_label = 'Tanimoto'

# getfp = lambda smi: AllChem.GetMorganFingerprint(Chem.MolFromSmiles(smi), 2, useFeatures=True)
# getfp_label = 'Morgan2Feat'

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


similarity_metric = DataStructs.BulkTanimotoSimilarity
similarity_label = "Tanimoto"

# 旧版 GetMorganFingerprint 返回的稀疏向量长度通常是 2**32 - 1
LEGACY_FP_SIZE = 2**32 - 1

morgan_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=LEGACY_FP_SIZE,
    atomInvariantsGenerator=(
        rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    ),
)


def getfp(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # 注意：这里使用 GetCountFingerprint
    # 不要使用 GetSparseCountFingerprint
    return morgan_generator.GetCountFingerprint(mol)


getfp_label = "Morgan2Feat"

# fps = list(np.load("/home/yuanluotian/workspace/data/ActiveRetro/single_step/retro_sim/fps.npy", allow_pickle=True))
# datasub = pd.read_csv("/home/yuanluotian/workspace/data/ActiveRetro/single_step/retro_sim/datasub.csv")
# datasub['prod_fp'] = fps
# datasub = None


def _reverse_reaction_smarts(retro_template):
    """
    Convert retrosynthetic SMARTS:
        product >> precursors
    to forward SMARTS:
        precursors >> product

    The forward template is suitable for vector.py RxnNode.tpl when
    rebuilding a parent molecule from child reactants.
    """
    if not retro_template or ">>" not in retro_template:
        return None

    left, right = retro_template.split(">>", 1)

    # retrosim_inference wraps only the product side as "(...)"
    # for rdchiral application. Remove that outer wrapper here.
    if left.startswith("(") and left.endswith(")"):
        left = left[1:-1]

    return f"{right}>>{left}"


def _canonicalize_precursor_component_for_dedup(smiles):
    """
    Canonicalize ONE precursor component for chemical deduplication.

    Deduplication rules:
        - atom-map numbers are metadata and are ignored
        - isotope labels used by RDChiral for atom lineage are ignored
        - formal charge is preserved
        - stereochemistry is preserved
        - RDKit canonical SMILES is used as the chemical identity

    A full SMILES -> Mol -> SMILES cycle is intentionally used so that
    equivalent SMILES serializations collapse to the same representation.
    """
    if not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        mol = Chem.Mol(mol)

        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

        # One more parse/canonicalize cycle makes the key independent of the
        # input atom ordering / serialization as much as possible.
        canonical_mol = Chem.MolFromSmiles(canonical)

        if canonical_mol is None:
            return None

        return Chem.MolToSmiles(
            canonical_mol,
            canonical=True,
            isomericSmiles=True,
        )

    except KeyboardInterrupt:
        raise

    except Exception:
        return None


def _precursor_set_dedup_key(prepared):
    """
    Build a chemical identity key for a complete precursor SET.

    Different reaction templates are considered duplicate single-step results
    when they generate the same chemically canonical precursor components,
    irrespective of precursor ordering.

    Important:
        Only the DEDUP KEY is sorted. prepared["reactants"] itself is NEVER
        reordered here, because its order must remain aligned with:
            - mapped_smiles
            - source_map_to_idx
            - broken_bond child 0 / child 1 indices

    Multiplicity is preserved. For example:
        (A, A) != (A, B)
    """
    if prepared is None:
        return None

    reactants = prepared.get(
        "reactants",
        [],
    )

    if not reactants:
        return None

    canonical_components = []

    for reactant in reactants:
        # mapped_smiles preserves stereochemistry. Atom-map numbers are
        # stripped inside _canonicalize_precursor_component_for_dedup().
        smiles = (
            reactant.get("mapped_smiles")
            or reactant.get("smiles")
        )

        canonical = _canonicalize_precursor_component_for_dedup(
            smiles
        )

        if canonical is None:
            return None

        canonical_components.append(
            canonical
        )

    # Chemical precursor-set identity must not depend on child ordering.
    canonical_components.sort()

    return tuple(
        canonical_components
    )


def _prepare_precursor_metadata(isotope_smiles, prod_smiles):
    """
    Convert rdchiral isotope-labelled precursor output into:
      - normal precursor SMILES
      - mapped precursor SMILES
      - vector.py-compatible broken_bond when unambiguous

    rdchiralReactants assigns isotope i+1 to product atom index i.
    These isotope labels are propagated into generated precursors.
    """
    if not isotope_smiles:
        return None

    product_mol = Chem.MolFromSmiles(prod_smiles)
    if product_mol is None:
        return None

    # rdchiralReactants assigns isotopes 1..N to atoms that come from
    # the queried product. Newly created precursor-only atoms are assigned
    # temporary isotope labels starting at 900 inside rdchiralRun().
    # Only 1..N therefore represent a real parent -> precursor atom mapping.
    n_parent_atoms = product_mol.GetNumAtoms()

    component_records = []

    for component_smi in isotope_smiles.split("."):
        mol = Chem.MolFromSmiles(component_smi)

        if mol is None:
            return None

        # Convert only parent-derived isotope identities into persistent
        # atom-map numbers. 900+ labels are RDChiral's temporary labels for
        # atoms introduced by the retrosynthetic template (e.g. leaving groups),
        # so they must NOT be interpreted as parent atom indices.
        for atom in mol.GetAtoms():
            isotope = int(atom.GetIsotope())

            if 1 <= isotope <= n_parent_atoms:
                atom.SetAtomMapNum(isotope)
            else:
                atom.SetAtomMapNum(0)

            # Isotopes are only a temporary transport mechanism here.
            atom.SetIsotope(0)

        mapped_smiles = Chem.MolToSmiles(
            mol,
            isomericSmiles=True,
            canonical=True,
        )

        # Parse the exact mapped representation that downstream code can use.
        mapped_mol = Chem.MolFromSmiles(mapped_smiles)

        if mapped_mol is None:
            return None

        source_map_to_idx = {
            atom.GetAtomMapNum(): atom.GetIdx()
            for atom in mapped_mol.GetAtoms()
            if 1 <= atom.GetAtomMapNum() <= n_parent_atoms
        }

        # Produce the ordinary SMILES representation for normal RetroSim use.
        plain_mol = Chem.Mol(mapped_mol)

        for atom in plain_mol.GetAtoms():
            atom.SetAtomMapNum(0)

        plain_smiles = Chem.MolToSmiles(
            plain_mol,
            isomericSmiles=False,
            canonical=True,
        )

        component_records.append(
            {
                "smiles": plain_smiles,
                "mapped_smiles": mapped_smiles,
                "source_map_to_idx": source_map_to_idx,
            }
        )

    # Deterministic child ordering. broken_bond[1] is interpreted as:
    # (atom index in child 0, atom index in child 1).
    component_records.sort(
        key=lambda item: (
            item["smiles"],
            item["mapped_smiles"],
        )
    )

    precursors = ".".join(
        item["smiles"]
        for item in component_records
    )

    broken_bond = None

    # The current vector.py representation assumes one product bond
    # disconnects into exactly two child molecules.
    if len(component_records) == 2:
        map0 = component_records[0]["source_map_to_idx"]
        map1 = component_records[1]["source_map_to_idx"]

        candidates = []

        for bond in product_mol.GetBonds():
            product_idx_a = bond.GetBeginAtomIdx()
            product_idx_b = bond.GetEndAtomIdx()

            # initialize_reactants_from_smiles:
            # product atom idx i -> isotope/map i+1
            source_a = product_idx_a + 1
            source_b = product_idx_b + 1

            if source_a in map0 and source_b in map1:
                candidates.append(
                    (
                        (product_idx_a, product_idx_b),
                        (map0[source_a], map1[source_b]),
                    )
                )

            elif source_b in map0 and source_a in map1:
                candidates.append(
                    (
                        (product_idx_b, product_idx_a),
                        (map0[source_b], map1[source_a]),
                    )
                )

        # Only report a broken bond when there is exactly one
        # unambiguous cross-component bond.
        if len(candidates) == 1:
            broken_bond = candidates[0]

    return {
        "precursors": precursors,
        "reactants": component_records,
        "broken_bond": broken_bond,
    }


def retrosim_inference(
    datasub,
    prod_smiles,
    timeout=30,
    return_metadata=False,
):
    """
    RetroSim single-step retrosynthesis.

    return_metadata=False
        Backward-compatible: return list[str] precursor SMILES.

    return_metadata=True
        Return list[dict], where each item contains:
            precursors
            reactants
            template          # forward SMARTS, for vector.py RxnNode.tpl
            retro_template    # SMARTS actually used by rdchiral
            broken_bond
            score
            source_reaction

    Before ranking, results from different reaction templates are chemically
    deduplicated by canonical precursor-set identity. If duplicate precursor
    sets are produced, only the highest-scoring metadata record is retained.
    """
    start_time = time.monotonic()

    rct = rdchiralReactants(prod_smiles)
    fp = getfp(prod_smiles)

    reference_fps = list(datasub["prod_fp"])
    sims = similarity_metric(fp, reference_fps)
    js = np.argsort(sims)[::-1]

    candidates = {}
    jx_cache = {}

    try:
        for j in js[:100]:
            if time.monotonic() - start_time > timeout:
                print(f"RetroSim timeout: {prod_smiles}")
                break

            try:
                j = int(j)
                jx = datasub.index[j]

                if jx in jx_cache:
                    (
                        retro_template,
                        forward_template,
                        rcts_ref_fp,
                        reaction_smiles,
                    ) = jx_cache[jx]

                else:
                    reaction_smiles = datasub.loc[
                        jx,
                        "rxn_smiles",
                    ]

                    extracted_template = process_an_example(
                        reaction_smiles,
                        super_general=True,
                    )

                    if not extracted_template:
                        continue

                    # Retrosynthetic SMARTS used by rdchiral:
                    # parent/product -> precursor(s)
                    retro_template = (
                        "("
                        + extracted_template.replace(
                            ">>",
                            ")>>",
                            1,
                        )
                    )

                    # Forward SMARTS stored in vector.py RxnNode:
                    # precursor(s) -> parent/product
                    forward_template = _reverse_reaction_smarts(
                        retro_template
                    )

                    reference_reactants = reaction_smiles.split(
                        ">",
                        1,
                    )[0]

                    rcts_ref_fp = getfp(
                        reference_reactants
                    )

                    jx_cache[jx] = (
                        retro_template,
                        forward_template,
                        rcts_ref_fp,
                        reaction_smiles,
                    )

                rxn = rdchiralReaction(
                    retro_template
                )

                # Keep isotope labels so that parent-product atom identity
                # survives into generated precursor molecules.
                isotope_outcomes = rdchiralRun(
                    rxn,
                    rct,
                    keep_isotopes=True,
                    combine_enantiomers=False,
                )

                for isotope_precursors in isotope_outcomes:
                    prepared = _prepare_precursor_metadata(
                        isotope_precursors,
                        prod_smiles,
                    )

                    if prepared is None:
                        continue

                    precursors = prepared["precursors"]

                    precursor_fp = getfp(
                        precursors
                    )

                    precursor_similarity = (
                        similarity_metric(
                            precursor_fp,
                            [rcts_ref_fp],
                        )[0]
                    )

                    score = (
                        precursor_similarity
                        * sims[j]
                    )

                    # -------------------------------------------------
                    # Chemical precursor-set deduplication.
                    #
                    # Different reaction templates can generate exactly the
                    # same precursor molecules. Do NOT use the raw precursor
                    # string, template, mapped atom numbering, or child order
                    # as chemical identity. Instead:
                    #   1. remove atom maps / temporary isotopes,
                    #   2. RDKit-canonicalize each precursor while preserving
                    #      stereochemistry and charge,
                    #   3. sort the canonical precursor components,
                    #   4. use that tuple as the unique chemical key.
                    #
                    # The original prepared/result object is left untouched
                    # so mapped_smiles and broken_bond remain consistent.
                    # -------------------------------------------------
                    dedup_key = _precursor_set_dedup_key(
                        prepared
                    )

                    if dedup_key is None:
                        continue

                    old = candidates.get(
                        dedup_key
                    )

                    # If different templates generate the same chemically
                    # canonical precursor set, keep the FULL metadata of the
                    # highest-scoring RetroSim proposal.
                    if old is None or score > old["score"]:
                        candidates[dedup_key] = {
                            "precursors": precursors,
                            "reactants": prepared["reactants"],
                            "template": forward_template,
                            "retro_template": retro_template,
                            "broken_bond": prepared["broken_bond"],
                            "score": float(score),
                            "source_reaction": reaction_smiles,
                        }

            except KeyboardInterrupt:
                print(
                    "\nRetroSim interrupted by user."
                )
                raise

            except Exception as error:
                print(
                    f"Template {j} failed: {error}"
                )
                continue

    except KeyboardInterrupt:
        print(
            "\nRetroSim interrupted by user."
        )
        raise

    ranked = sorted(
        candidates.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:50]

    if return_metadata:
        return ranked

    # Preserve the original API by default.
    return [
        item["precursors"]
        for item in ranked
    ]


# def retrosim_inference(datasub, prod_smiles, timeout=30):
#     # global datasub
#     t0 = time.time()
#     jx_cache = {}
#     rct = rdchiralReactants(prod_smiles)
#     fp = getfp(prod_smiles)
#     sims = similarity_metric(fp, [fp_ for fp_ in datasub['prod_fp']])
#     js = np.argsort(sims)[::-1]
#     probs = {}
#     for i, j in enumerate(js[:100]):
#         try:
#             jx = datasub.index[j]
#             if jx in jx_cache:
#                 (template, rcts_ref_fp) = jx_cache[jx]
#             else:
#                 template = '(' + process_an_example(datasub['rxn_smiles'][jx], super_general=True).replace('>>', ')>>')
#                 rcts_ref_fp = getfp(datasub['rxn_smiles'][jx].split('>')[0])
#                 jx_cache[jx] = (template, rcts_ref_fp)
#             rxn = rdchiralReaction(template)
#             outcomes = rdchiralRun(rxn, rct, combine_enantiomers=False)
#             for precursors in outcomes:
#                 precursors_fp = getfp(precursors)
#                 precursors_sim = similarity_metric(precursors_fp, [rcts_ref_fp])[0]
#                 if precursors in probs:
#                     probs[precursors] = max(probs[precursors], precursors_sim * sims[j])
#                 else:
#                     probs[precursors] = precursors_sim * sims[j]
#             if time.time()-t0>timeout:
#                 raise TimeoutError
#         except Exception as e:
#             if isinstance(e, TimeoutError):
#                 break
#             elif isinstance(e, KeyboardInterrupt):
#                 raise e
#             else:
#                 continue
#     testlimit = 50
#     mols = []
#     for r, (prec, prob) in enumerate(sorted(probs.items(), key=lambda x:x[1], reverse=True)[:testlimit]):
#         mols.append(Chem.MolFromSmiles(prec))
#     results = [safe_canonicalize(Chem.MolToSmiles(x, True)) for x in mols]
#     results = [x for x in results if x !=None]
#     return results

# def retrosim_generate(product):
#     reactants = retrosim_inference(product, timeout=15)
#     return [r+">>"+product for r in reactants]

# class RetroSim_API:
#     def __init__(self, fps_path, csv_path, timeout=15) -> None:
#         self.timeout = timeout
#         fps = list(np.load(fps_path, allow_pickle=True))
#         global datasub
#         datasub = pd.read_csv(csv_path)
#         datasub['prod_fp'] = fps

#     def inference(self, mols, num_cores):
#         return parallel(retrosim_generate, mols, num_cores, "RetroSim inference")
    
#     def serial_inference(self, mols):
#         res = []
#         for mol in mols:
#             res.append(retrosim_generate(mol))
#         return res

