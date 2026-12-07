import src.smoking_status_dataset as  ss_dataset
import src.smoking_status_prevalence_calc as ss_prev_calc


def load_apply_compute_plot(conn, config, compute_prevalence, plot_by_factor, 
                             load_step, grouping, plot_type, pre_process=None):
    df, conn = ss_dataset.load_data(config, load_step=load_step, connection=conn)
    if pre_process:
        df = pre_process(df)
    df = ss_prev_calc.apply_hierarchy(df)
    prev = compute_prevalence(df, grouping=grouping)
    plot_by_factor(df, prev, grouping=grouping, type=plot_type)
    return df, prev, conn