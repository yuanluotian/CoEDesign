from route_editing.reaction_editor import edit_reaction_route


def edit_synthesis_route(state, pose_evolution, modification_guidance, *, constraints=None, mode="reaction", seed=42):
    if mode not in {"reaction", "reaction_scan", "reaction_sample"}:
        raise ValueError(f"Unsupported synthesis editing mode: {mode}")
    return edit_reaction_route(state, modification_guidance, constraints=constraints, mode=mode, seed=seed)
